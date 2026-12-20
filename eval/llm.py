"""Groq calls for the eval: cached on disk, paced, and capped per day."""
import json
import time
from datetime import datetime, timezone

from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY
from eval import configs
from eval.corpus import sha256

LLM_DIR = configs.CACHE_DIR / "llm"
LEDGER_PATH = configs.CACHE_DIR / "ledger.json"
EXPECTED_OUTPUT_TOKENS = 1800
ATTEMPTS = 3


class QuotaReached(RuntimeError):
    pass


class Ledger:
    """Requests and tokens spent per model per UTC day, plus per-minute pacing."""

    def __init__(self, path=LEDGER_PATH):
        self.path = path
        self.recent = []  # (time, tokens) within the last minute

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def today(self, model):
        day = datetime.now(timezone.utc).date().isoformat()
        return self._read().get(day, {}).get(model, {"requests": 0, "tokens": 0})

    def add(self, model, requests=0, tokens=0):
        data = self._read()
        day = datetime.now(timezone.utc).date().isoformat()
        used = data.setdefault(day, {}).setdefault(model, {"requests": 0, "tokens": 0})
        used["requests"] += requests
        used["tokens"] += tokens
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))

    def wait_for_slot(self, model, estimate):
        used = self.today(model)
        if (used["requests"] >= configs.MAX_REQUESTS_PER_DAY
                or used["tokens"] + estimate > configs.MAX_TOKENS_PER_DAY):
            raise QuotaReached(f"Daily cap reached for {model}: {used}. Run again tomorrow.")
        while True:
            now = time.time()
            self.recent = [(t, n) for t, n in self.recent if now - t < 60]
            fits = (len(self.recent) < configs.MAX_REQUESTS_PER_MINUTE
                    and sum(n for _, n in self.recent) + estimate <= configs.MAX_TOKENS_PER_MINUTE)
            if fits or not self.recent:
                return
            time.sleep(max(1.0, 60 - (now - self.recent[0][0])))


class CachedLLM:
    def __init__(self, model, reasoning_effort="low", ledger=None):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.ledger = ledger or Ledger()
        self._client = None

    def _structured_client(self, schema, method):
        if self._client is None:
            # max_retries=0: hidden retries would spend quota the ledger can't see.
            self._client = ChatGroq(
                groq_api_key=GROQ_API_KEY, model_name=self.model, temperature=0, timeout=60,
                max_retries=0, reasoning_effort=self.reasoning_effort,
            )
        return self._client.with_structured_output(schema, method=method, include_raw=True)

    def structured(self, prompt, schema, method="json_schema"):
        """The model's answer as a `schema` instance. Failures raise and are never cached."""
        key = sha256(json.dumps(
            [self.model, self.reasoning_effort, schema.model_json_schema(), prompt], sort_keys=True
        ))
        path = LLM_DIR / f"{key}.json"
        if path.exists():
            return schema.model_validate(json.loads(path.read_text(encoding="utf-8"))["response"])

        estimate = len(prompt) // 4 + EXPECTED_OUTPUT_TOKENS
        for attempt in range(1, ATTEMPTS + 1):
            self.ledger.wait_for_slot(self.model, estimate)
            self.ledger.add(self.model, requests=1)
            start = time.time()
            try:
                result = self._structured_client(schema, method).invoke(prompt)
                latency_ms = round((time.time() - start) * 1000, 2)
                usage = getattr(result["raw"], "usage_metadata", None) or {}
                tokens = usage.get("total_tokens", estimate)
                self.ledger.add(self.model, tokens=tokens)
                self.ledger.recent.append((time.time(), tokens))
                if result["parsed"] is None:
                    raise ValueError(f"Unparseable response: {result['parsing_error']}")
            except Exception as e:
                if attempt == ATTEMPTS:
                    raise
                print(f"  call failed ({type(e).__name__}: {str(e)[:200]}); retrying")
                self.ledger.recent.append((time.time(), estimate))
                time.sleep(20 * attempt)
                continue

            LLM_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "response": result["parsed"].model_dump(), "latency_ms": latency_ms, "tokens": tokens,
            }, ensure_ascii=False), encoding="utf-8")
            return result["parsed"]
