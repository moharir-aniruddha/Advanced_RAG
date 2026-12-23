"""Gateway: cache, daily ledger, rate limiter, backoff, and that a quota stop cannot be swallowed."""
import json

import pytest
from pydantic import BaseModel

from eval import llm
from eval.llm import CachedLLM, Gateway, Ledger, LLMOutputError, QuotaStop, RateLimiter


class Msg:
    def __init__(self, content, total=100):
        self.content = content
        self.usage_metadata = {"total_tokens": total}


class RateLimitError(Exception):
    status_code = 429


class Shape(BaseModel):
    queries: list


class FakeInner:
    """Plays a script of results/exceptions; counts calls."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return Msg(item)

    def with_structured_output(self, schema, include_raw=False, **kw):
        outer = self

        class View:
            def invoke(self, prompt):
                outer.calls += 1
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                if item is None:
                    return {"raw": Msg("x"), "parsed": None, "parsing_error": ValueError("bad")}
                return {"raw": Msg("x"), "parsed": schema(**item), "parsing_error": None}
        return View()


def make(tmp_path, *script, max_requests=100, max_tokens=10**6, today=lambda: "2026-01-01", sleeps=None, attempts=3):
    sleeps = sleeps if sleeps is not None else []
    ledger = Ledger(tmp_path / "ledger.json", "m", max_requests, max_tokens, today=today)
    inner = FakeInner(*script)
    gw = Gateway(inner, "m", ledger, RateLimiter(1000, 10**9), tmp_path / "cache",
                 sleep=sleeps.append, clock=iter(range(0, 10**6, 1)).__next__, max_attempts=attempts)
    return gw, inner, ledger, sleeps


# ---- cache ---------------------------------------------------------------------------------

def test_second_identical_call_is_free(tmp_path):
    gw, inner, ledger, _ = make(tmp_path, "hello")
    first = gw.complete("prompt")
    again = gw.complete("prompt")
    assert (first.value, first.cached, again.value, again.cached) == ("hello", False, "hello", True)
    assert inner.calls == 1 and ledger.usage()["requests"] == 1


def test_cache_survives_a_new_gateway_and_keeps_original_latency(tmp_path):
    gw, _, _, _ = make(tmp_path, "hello")
    live = gw.complete("p")
    gw2, inner2, _, _ = make(tmp_path)  # empty script: any real call would fail
    hit = gw2.complete("p")
    assert hit.cached and hit.value == "hello" and hit.elapsed_ms == live.elapsed_ms > 0
    assert inner2.calls == 0


def test_schema_results_round_trip_through_the_cache(tmp_path):
    gw, _, _, _ = make(tmp_path, {"queries": ["a", "b"]})
    first = gw.complete("p", Shape)
    gw2, inner2, _, _ = make(tmp_path)
    again = gw2.complete("p", Shape)
    assert isinstance(again.value, Shape) and again.value.queries == ["a", "b"] and inner2.calls == 0
    assert first.value == again.value


def test_cache_key_depends_on_model_schema_and_prompt(tmp_path):
    gw, _, _, _ = make(tmp_path, "a")
    assert len({gw.key("p", None), gw.key("p", Shape), gw.key("q", None)}) == 3


def test_uncacheable_results_are_not_stored(tmp_path):
    gw, inner, _, _ = make(tmp_path, {"queries": []}, {"queries": ["real"]})
    cacheable = llm.rewriter_cacheable
    empty = gw.complete("p", Shape, cacheable)
    real = gw.complete("p", Shape, cacheable)  # the empty fallback was not cached, so this is a new call
    assert empty.value.queries == [] and real.value.queries == ["real"] and inner.calls == 2
    assert gw.complete("p", Shape, cacheable).cached


def test_unparseable_structured_output_is_an_error_not_a_cached_value(tmp_path):
    gw, _, ledger, _ = make(tmp_path, None)
    with pytest.raises(LLMOutputError):
        gw.complete("p", Shape)
    assert not list((tmp_path / "cache").glob("*.json")) and len(gw.errors) == 1
    assert ledger.usage()["requests"] == 1  # the call used quota and is counted once


# ---- ledger ----------------------------------------------------------------------------------

def test_ledger_stops_at_the_daily_request_cap(tmp_path):
    gw, inner, ledger, _ = make(tmp_path, "a", "b", "c", max_requests=2)
    gw.complete("1"); gw.complete("2")
    with pytest.raises(QuotaStop) as stop:
        gw.complete("3")
    assert "request cap" in stop.value.reason and inner.calls == 2


def test_ledger_stops_at_the_token_cap(tmp_path):
    gw, _, _, _ = make(tmp_path, "a", max_tokens=50)
    with pytest.raises(QuotaStop) as stop:
        gw.complete("x" * 400)  # estimated > 50 tokens
    assert "token cap" in stop.value.reason


def test_ledger_persists_and_resets_on_a_new_day(tmp_path):
    day = ["2026-01-01"]
    gw, _, ledger, _ = make(tmp_path, "a", "b", max_requests=1, today=lambda: day[0])
    gw.complete("1")
    reread = Ledger(tmp_path / "ledger.json", "m", 1, 10**6, today=lambda: day[0])
    assert reread.usage()["requests"] == 1
    with pytest.raises(QuotaStop):
        gw.complete("2")
    day[0] = "2026-01-02"
    assert gw.complete("2").value == "b"  # new day: quota available again; day 1 is cached


# ---- backoff ---------------------------------------------------------------------------------

def test_per_minute_429_is_waited_out_and_retried(tmp_path):
    err = RateLimitError("Rate limit reached on tokens per minute (TPM). Please try again in 3.5s.")
    gw, inner, _, sleeps = make(tmp_path, err, "ok")
    assert gw.complete("p").value == "ok"
    assert sleeps == [3.5] and inner.calls == 2


def test_per_day_429_stops_the_run(tmp_path):
    err = RateLimitError("Rate limit reached for model on requests per day (RPD): Limit 100, Used 100. Try again in 5m.")
    gw, _, _, sleeps = make(tmp_path, err)
    with pytest.raises(QuotaStop) as stop:
        gw.complete("p")
    assert "daily limit" in stop.value.reason and sleeps == []


def test_a_429_that_never_clears_stops_the_run(tmp_path):
    gw, _, _, sleeps = make(tmp_path, *[RateLimitError("rate limit, try again in 1s")] * 3, attempts=3)
    with pytest.raises(QuotaStop):
        gw.complete("p")
    assert len(sleeps) == 3


def test_other_errors_are_recorded_and_raised(tmp_path):
    gw, _, _, _ = make(tmp_path, ValueError("boom"))
    with pytest.raises(ValueError):
        gw.complete("p")
    assert gw.errors == [{"model": "m", "error": "boom"}]


def test_retry_after_parsing():
    assert llm.retry_after_seconds(Exception("Please try again in 1m26.4s.")) == pytest.approx(86.4)
    assert llm.retry_after_seconds(Exception("try again in 7.2s")) == pytest.approx(7.2)
    assert llm.retry_after_seconds(Exception("nothing")) is None


# ---- a quota stop must get through the rewriter's `except Exception` ---------------------------------

def test_quota_stop_is_not_swallowed_by_the_query_rewriter(tmp_path):
    from app.query_transform.query_rewriter import QueryRewriter

    gw, _, _, _ = make(tmp_path, RateLimitError("Rate limit on requests per day (RPD)"))
    rewriter = QueryRewriter(CachedLLM(gw))
    with pytest.raises(QuotaStop):
        rewriter.rewrite("what is recall?", "")


def test_other_rewriter_failures_still_fall_back_but_are_recorded_and_uncached(tmp_path):
    from app.query_transform.query_rewriter import QueryRewriter

    gw, _, _, _ = make(tmp_path, ValueError("schema broke"))
    assert QueryRewriter(CachedLLM(gw)).rewrite("what is recall?", "") == ["what is recall?"]
    assert len(gw.errors) == 1 and not list((tmp_path / "cache").glob("*.json"))


def test_cached_llm_mimics_the_app_interface(tmp_path):
    gw, _, _, _ = make(tmp_path, "answer text", {"queries": ["q1"]})
    model = CachedLLM(gw, llm.rewriter_cacheable)
    assert model.invoke("p").content == "answer text"
    assert model.with_structured_output(Shape).invoke("p2").queries == ["q1"]


# ---- rate limiter --------------------------------------------------------------------------------

def test_rate_limiter_spaces_requests_past_the_per_minute_limit():
    now = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(rpm=2, tpm=10**9, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait(10)
    assert len(waits) == 1 and waits[0] >= 59.9  # the third request waits for the first to age out


def test_rate_limiter_respects_tokens_per_minute():
    now = [0.0]
    waits = []
    limiter = RateLimiter(rpm=100, tpm=1000, clock=lambda: now[0], sleep=lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)))
    limiter.wait(600)
    limiter.wait(600)  # 1200 > 1000 in the window, must wait
    assert waits


def test_ledger_file_is_valid_json(tmp_path):
    gw, _, ledger, _ = make(tmp_path, "a")
    gw.complete("p")
    data = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert data["days"]["2026-01-01"] == {"requests": 1, "tokens": 100}


def test_structured_method_is_passed_to_the_model_and_is_part_of_the_cache_key(tmp_path):
    seen = []

    class Inner(FakeInner):
        def with_structured_output(self, schema, include_raw=False, **kw):
            seen.append(kw.get("method"))
            return super().with_structured_output(schema, include_raw=include_raw)

    ledger = Ledger(tmp_path / "ledger.json", "m", 100, 10**6, today=lambda: "2026-01-01")
    gw = Gateway(Inner({"queries": ["a"]}, {"queries": ["b"]}), "m", ledger, RateLimiter(1000, 10**9),
                 tmp_path / "cache", sleep=lambda s: None, clock=iter(range(0, 10**6)).__next__)
    model = CachedLLM(gw)
    assert model.with_structured_output(Shape, method="json_schema").invoke("p").queries == ["a"]
    assert model.with_structured_output(Shape).invoke("p").queries == ["b"]  # other mode: not a cache hit
    assert seen == ["json_schema", None]
    assert model.with_structured_output(Shape, method="json_schema").invoke("p").queries == ["a"]  # cached
