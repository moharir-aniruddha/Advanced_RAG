"""Every LLM call of an evaluation goes through here: cache, daily ledger, rate limiter, backoff.

* Cache: identical (model, kind, schema, prompt) is answered from disk and costs no quota, so a
  run resumes across days and a second run makes 0 new calls.
* Ledger: counts requests and tokens per model per UTC day and raises QuotaStop at the cap.
* Backoff: a per-minute 429 is waited out (a few attempts); a per-day 429 stops the run.
* QuotaStop derives from BaseException on purpose. QueryRewriter wraps its call in
  `except Exception` and silently falls back to the raw query; a quota stop must get through that.
* Failed or degenerate outputs are never cached, so a fallback is not frozen into the results.
"""
import hashlib
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from eval import config


class QuotaStop(BaseException):
    """Stop the run: a quota is used up (or a 429 persisted). Resume later; the cache keeps progress."""

    def __init__(self, reason, model=""):
        super().__init__(reason)
        self.reason = reason
        self.model = model


class LLMOutputError(Exception):
    """The model answered but the output could not be parsed into the requested schema."""

    def __init__(self, message, tokens=0):
        super().__init__(message)
        self.tokens = tokens


def estimate_tokens(text):
    return max(1, len(text) // 4)


# ---- 429 handling ----------------------------------------------------------------------------

def is_rate_limit_error(exc):
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).lower()
    return status == 429 or "rate limit" in text or "rate_limit" in text or "error code: 429" in text


def is_daily_limit_error(exc):
    text = str(exc).lower()
    return any(m in text for m in ("per day", "(rpd)", "(tpd)", "requests per day", "tokens per day"))


_RETRY_RE = re.compile(r"try again in\s+(?:(\d+)m)?\s*([\d.]+)s", re.IGNORECASE)


def retry_after_seconds(exc):
    """Seconds the API asked us to wait ("try again in 1m26.4s" or a Retry-After header), or None."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers and headers.get("retry-after"):
        try:
            return float(headers["retry-after"])
        except ValueError:
            pass
    m = _RETRY_RE.search(str(exc))
    if m:
        return float(m.group(1) or 0) * 60 + float(m.group(2))
    return None


# ---- ledger and rate limiter ---------------------------------------------------------------------

def utc_today():
    return datetime.now(timezone.utc).date().isoformat()


class Ledger:
    """Requests and tokens used per UTC day for one model, persisted so days add up across runs."""

    def __init__(self, path, model, max_requests, max_tokens, today=utc_today):
        self.path, self.model = Path(path), model
        self.max_requests, self.max_tokens, self.today = max_requests, max_tokens, today
        self._days = json.loads(self.path.read_text(encoding="utf-8"))["days"] if self.path.exists() else {}

    def usage(self):
        return dict(self._days.get(self.today(), {"requests": 0, "tokens": 0}))

    def check(self, est_tokens=0):
        u = self.usage()
        if u["requests"] + 1 > self.max_requests:
            raise QuotaStop(f"daily request cap reached for {self.model} ({u['requests']}/{self.max_requests})", self.model)
        if u["tokens"] + est_tokens > self.max_tokens:
            raise QuotaStop(f"daily token cap reached for {self.model} ({u['tokens']}/{self.max_tokens})", self.model)

    def record(self, tokens):
        day = self._days.setdefault(self.today(), {"requests": 0, "tokens": 0})
        day["requests"] += 1
        day["tokens"] += int(tokens)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": self.model, "days": self._days}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


class RateLimiter:
    """Keeps requests and estimated tokens under the per-minute limits (sliding 60 s window)."""

    def __init__(self, rpm, tpm, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.window = deque()  # [time, tokens]

    def wait(self, est_tokens):
        while True:
            now = self.clock()
            while self.window and now - self.window[0][0] >= 60:
                self.window.popleft()
            used_tokens = sum(t for _, t in self.window)
            fits = len(self.window) < self.rpm and (used_tokens + est_tokens <= self.tpm or not self.window)
            if fits:
                self.window.append([now, est_tokens])
                return
            self.sleep(max(0.1, 60 - (now - self.window[0][0]) + 0.05))

    def settle(self, actual_tokens):
        if self.window:
            self.window[-1][1] = actual_tokens


# ---- the gateway -------------------------------------------------------------------------------------

@dataclass
class CallResult:
    value: object
    cached: bool
    elapsed_ms: float
    tokens: int


class Gateway:
    """One model. complete(prompt[, schema]) -> CallResult, cached, rate-limited, ledgered."""

    def __init__(self, inner, model, ledger, limiter, cache_dir, structured_method=None,
                 sleep=time.sleep, clock=time.perf_counter, max_attempts=config.MAX_ATTEMPTS, est_output_tokens=800):
        self.inner, self.model, self.ledger, self.limiter = inner, model, ledger, limiter
        self.cache_dir = Path(cache_dir)
        self.structured_method = structured_method or None
        self.sleep, self.clock, self.max_attempts = sleep, clock, max_attempts
        self.est_output_tokens = est_output_tokens
        self.calls = []   # one entry per finished complete(): {"schema", "cached", "elapsed_ms", "tokens"}
        self.errors = []  # non-quota failures (these may be swallowed by the caller, so we keep them)

    def key(self, prompt, schema, method=None):
        kind = schema.__name__ if schema else "text"
        method = method or self.structured_method
        if schema is not None and method:
            kind += f"|{method}"  # a different output mode can give a different answer
        return hashlib.sha256(f"{self.model}\n0\n{kind}\n{prompt}".encode("utf-8")).hexdigest()

    def complete(self, prompt, schema=None, cacheable=lambda value: True, method=None):
        key = self.key(prompt, schema, method)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            value = schema.model_validate(rec["value"]) if schema else rec["value"]
            self.calls.append({"schema": rec["schema"], "cached": True, "elapsed_ms": rec["elapsed_ms"], "tokens": 0})
            return CallResult(value, True, rec["elapsed_ms"], 0)

        est = estimate_tokens(prompt) + self.est_output_tokens
        for attempt in range(self.max_attempts):
            self.ledger.check(est)
            self.limiter.wait(est)
            start = self.clock()
            try:
                value, tokens = self._call(prompt, schema, method)
            except QuotaStop:
                raise
            except Exception as exc:  # noqa: BLE001
                self.ledger.record(getattr(exc, "tokens", 0))  # the attempt used a request either way
                if is_rate_limit_error(exc):
                    if is_daily_limit_error(exc):
                        raise QuotaStop(f"daily limit hit for {self.model}: {exc}", self.model) from exc
                    self.sleep(min(90.0, retry_after_seconds(exc) or 10.0 * 2 ** attempt))
                    continue
                self.errors.append({"model": self.model, "error": str(exc)})
                raise
            elapsed_ms = round((self.clock() - start) * 1000, 2)
            self.ledger.record(tokens)
            self.limiter.settle(tokens)
            if cacheable(value):
                self._store(path, schema, value, elapsed_ms, tokens)
            self.calls.append({"schema": schema.__name__ if schema else "text", "cached": False,
                               "elapsed_ms": elapsed_ms, "tokens": tokens})
            return CallResult(value, False, elapsed_ms, tokens)
        raise QuotaStop(f"rate limit persisted after {self.max_attempts} attempts for {self.model}", self.model)

    def _call(self, prompt, schema, method=None):
        if schema is None:
            msg = self.inner.invoke(prompt)
            usage = getattr(msg, "usage_metadata", None) or {}
            tokens = usage.get("total_tokens") or estimate_tokens(prompt) + estimate_tokens(msg.content or "")
            return msg.content, int(tokens)
        method = method or self.structured_method
        kwargs = {"method": method} if method else {}
        out = self.inner.with_structured_output(schema, include_raw=True, **kwargs).invoke(prompt)
        parsed = out.get("parsed")
        raw = out.get("raw")
        usage = (getattr(raw, "usage_metadata", None) or {}) if raw is not None else {}
        tokens = usage.get("total_tokens") or estimate_tokens(prompt) + self.est_output_tokens // 2
        if parsed is None:
            raise LLMOutputError(f"output did not match {schema.__name__}: {out.get('parsing_error')}", tokens)
        return parsed, int(tokens)

    def _store(self, path, schema, value, elapsed_ms, tokens):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = value.model_dump() if isinstance(value, BaseModel) else value
        record = {
            "model": self.model, "schema": schema.__name__ if schema else "text",
            "value": payload, "elapsed_ms": elapsed_ms, "tokens": tokens,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


class _Message:
    """Minimal stand-in for langchain's AIMessage: the generator only reads .content."""

    def __init__(self, content):
        self.content = content


class _StructuredView:
    def __init__(self, gateway, schema, cacheable, method=None):
        self.gateway, self.schema, self.cacheable, self.method = gateway, schema, cacheable, method

    def invoke(self, prompt, *args, **kwargs):
        return self.gateway.complete(prompt, self.schema, self.cacheable, self.method).value


class CachedLLM:
    """Drop-in for the app's llm (invoke / with_structured_output) on top of a Gateway."""

    def __init__(self, gateway, cacheable=None):
        self.gateway = gateway
        self.cacheable = cacheable or (lambda value: True)

    def invoke(self, prompt, *args, **kwargs):
        return _Message(self.gateway.complete(prompt).value)

    def with_structured_output(self, schema, **kwargs):
        return _StructuredView(self.gateway, schema, self.cacheable, kwargs.get("method"))


class GatewayJudgeClient:
    """The client interface eval.judge.Judge expects: structured(prompt, schema)."""

    def __init__(self, gateway):
        self.gateway = gateway

    def structured(self, prompt, schema):
        return self.gateway.complete(prompt, schema).value


def rewriter_cacheable(value):
    """Do not freeze the QueryRewriter's empty-result fallback into the cache."""
    queries = getattr(value, "queries", None)
    return queries is None or any(q and q.strip() for q in queries)


def build_gateway(model, ledger_dir, cache_dir, structured_method=None, daily_requests=None, daily_tokens=None):
    """Real gateway for a Groq chat model: temperature 0, no hidden client retries."""
    from langchain_groq import ChatGroq
    from app.config import GROQ_API_KEY

    inner = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=model, temperature=0, timeout=90, max_retries=0)
    requests = daily_requests or config.DAILY_APP_REQUESTS
    tokens = daily_tokens or config.DAILY_APP_TOKENS
    ledger = Ledger(
        Path(ledger_dir) / f"{model.replace('/', '__')}.json", model,
        int(requests * config.LEDGER_HARD_CAP), int(tokens * config.LEDGER_HARD_CAP),
    )
    return Gateway(inner, model, ledger, RateLimiter(config.RPM_LIMIT, config.TPM_LIMIT), cache_dir, structured_method)
