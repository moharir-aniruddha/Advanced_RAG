"""Judge tests with a fake client: prompts, parsing of good and bad output, caching, family check."""
import json

import pytest
from pydantic import BaseModel

from eval import judge as J
from eval import metrics
from eval.metrics import Chunk

ENTRY = {
    "id": "q1", "category": "simple", "question": "What is precision?",
    "ground_truth": "Fraction of retrieved documents that are relevant.",
    "expected_information": "The retrieved context should contain information that defines precision.",
}
CHUNKS = [Chunk(1, 0, 10, "Precision is the fraction..."), Chunk(2, 0, 10, "Unrelated text"), Chunk(3, 0, 10, "More")]


class FakeClient:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def structured(self, prompt, schema):
        self.prompts.append((prompt, schema))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def ctx_json(labels=(True, False, True), expected=True):
    return {
        "chunk_labels": [{"chunk": i, "relevant": r, "reason": f"r{i}"} for i, r in enumerate(labels, 1)],
        "contains_expected_information": expected,
        "reason": "ok",
    }


def ans_json(**over):
    base = {
        "claims": [
            {"claim": "Precision is a fraction", "supported": True, "reason": "chunk 1"},
            {"claim": "It was invented in 1950", "supported": False, "reason": "not in context"},
            {"claim": "It uses retrieved docs", "supported": True, "reason": "chunk 1"},
            {"claim": "It is relevant-only", "supported": True, "reason": "chunk 1"},
        ],
        "correctness": 0.5, "correctness_reason": "partly", "relevancy": 0.9, "relevancy_reason": "on topic",
    }
    base.update(over)
    return base


# ---- parsing context verdicts ------------------------------------------------------------------

def test_context_verdict_orders_labels_by_chunk_number():
    raw = ctx_json()
    raw["chunk_labels"].reverse()
    v = J.parse_context_verdict(raw, 3)
    assert v.labels == [True, False, True]
    assert v.reasons == ["r1", "r2", "r3"]
    assert v.contains_expected_information is True


@pytest.mark.parametrize("bad", [
    {"chunk_labels": [], "contains_expected_information": True, "reason": ""},                    # no labels
    {"chunk_labels": ctx_json()["chunk_labels"][:2], "contains_expected_information": True, "reason": ""},  # missing chunk
    {**ctx_json(), "chunk_labels": ctx_json()["chunk_labels"] + [{"chunk": 3, "relevant": True, "reason": ""}]},  # duplicate
    {**ctx_json(), "chunk_labels": [{"chunk": 4, "relevant": True, "reason": ""}] + ctx_json()["chunk_labels"][:2]},
    {"chunk_labels": "yes"},
    {},
])
def test_context_verdict_rejects_incomplete_labels(bad):
    with pytest.raises(J.JudgeParseError):
        J.parse_context_verdict(bad, 3)


def test_json_strings_and_code_fences_are_accepted():
    text = json.dumps(ctx_json())
    assert J.parse_context_verdict(text, 3).labels == [True, False, True]
    assert J.parse_context_verdict(f"```json\n{text}\n```", 3).labels == [True, False, True]


@pytest.mark.parametrize("raw", ["not json at all", "[1, 2]", "", None, 42, '{"chunk_labels": [}'])
def test_unparseable_output_raises_parse_error(raw):
    with pytest.raises(J.JudgeParseError):
        J.parse_context_verdict(raw, 3)


# ---- parsing answer verdicts and claim scoring ---------------------------------------------------

def test_answer_verdict_gives_claim_scores():
    v = J.parse_answer_verdict(ans_json())
    assert metrics.faithfulness_score([c.supported for c in v.claims]) == 0.75
    assert v.correctness == 0.5 and v.relevancy == 0.9
    assert v.correctness_reason == "partly"


def test_answer_without_claims_has_no_faithfulness_score():
    v = J.parse_answer_verdict(ans_json(claims=[]))
    assert metrics.faithfulness_score([c.supported for c in v.claims]) is None


@pytest.mark.parametrize("value", [0, 0.5, 1, 1.0])
def test_correctness_accepts_only_0_half_1(value):
    assert J.parse_answer_verdict(ans_json(correctness=value)).correctness == float(value)


@pytest.mark.parametrize("value", [0.7, 2, -1, "1", True, None])
def test_correctness_rejects_other_values(value):
    with pytest.raises(J.JudgeParseError):
        J.parse_answer_verdict(ans_json(correctness=value))


@pytest.mark.parametrize("value", [1.5, -0.1, "high", None, False])
def test_relevancy_must_be_a_number_in_0_1(value):
    with pytest.raises(J.JudgeParseError):
        J.parse_answer_verdict(ans_json(relevancy=value))


def test_claim_missing_its_supported_flag_is_rejected():
    bad = ans_json(claims=[{"claim": "x", "reason": "r"}])
    with pytest.raises(J.JudgeParseError):
        J.parse_answer_verdict(bad)


def test_pydantic_objects_are_accepted_as_judge_output():
    obj = J.AnswerJudgement.model_validate(ans_json())
    assert J.parse_answer_verdict(obj).correctness == 0.5


# ---- prompts ---------------------------------------------------------------------------------------

def test_context_prompt_has_question_truth_expected_info_and_numbered_chunks():
    p = J.build_context_prompt(ENTRY, CHUNKS)
    for needle in (ENTRY["question"], ENTRY["ground_truth"], ENTRY["expected_information"],
                   "[Chunk 1]", "[Chunk 3]", "page 2", "Precision is the fraction..."):
        assert needle in p


def test_vague_questions_get_the_lenient_rubric():
    vague = {**ENTRY, "category": "vague"}
    assert "lenient" in J.build_answer_prompt(vague, "a", CHUNKS).lower()
    assert "lenient" not in J.build_answer_prompt(ENTRY, "a", CHUNKS).lower()


# ---- the Judge wrapper ----------------------------------------------------------------------------------

def test_judge_returns_parsed_verdicts_and_asks_for_the_right_schema():
    client = FakeClient(ctx_json(), ans_json())
    j = J.Judge(client, "fake-judge")
    c = j.judge_context(ENTRY, CHUNKS)
    a = j.judge_answer(ENTRY, "Precision is a fraction [1].", CHUNKS)
    assert c.ok and c.verdict.labels == [True, False, True]
    assert a.ok and a.verdict.relevancy == 0.9
    assert [s for _, s in client.prompts] == [J.ContextJudgement, J.AnswerJudgement]
    assert j.calls == 2


def test_bad_output_is_reported_not_retried():
    client = FakeClient("garbage")
    out = J.Judge(client, "m").judge_context(ENTRY, CHUNKS)
    assert not out.ok and "not valid JSON" in out.error and out.raw == "garbage"
    assert len(client.prompts) == 1  # no retry: every call costs quota


def test_client_exception_becomes_a_failed_outcome():
    out = J.Judge(FakeClient(RuntimeError("429 rate limited")), "m").judge_answer(ENTRY, "a", CHUNKS)
    assert not out.ok and "429 rate limited" in out.error


def test_cache_saves_reasons_and_avoids_a_second_call(tmp_path):
    cache = J.DiskJudgeCache(tmp_path)
    client = FakeClient(ctx_json())
    first = J.Judge(client, "m", cache).judge_context(ENTRY, CHUNKS)
    again = J.Judge(FakeClient(), "m", cache).judge_context(ENTRY, CHUNKS)  # empty fake: a call would raise
    assert first.ok and again.ok and again.cached and not first.cached
    saved = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert saved["raw"]["chunk_labels"][0]["reason"] == "r1"  # every reason is kept
    assert saved["model"] == "m" and ENTRY["question"] in saved["prompt"]


def test_cache_key_depends_on_model_and_prompt(tmp_path):
    cache = J.DiskJudgeCache(tmp_path)
    J.Judge(FakeClient(ctx_json()), "model-a", cache).judge_context(ENTRY, CHUNKS)
    other = FakeClient(ctx_json())
    J.Judge(other, "model-b", cache).judge_context(ENTRY, CHUNKS)
    assert len(other.prompts) == 1 and len(list(tmp_path.glob("*.json"))) == 2


def test_unparseable_output_is_cached_so_it_is_not_paid_for_twice(tmp_path):
    cache = J.DiskJudgeCache(tmp_path)
    J.Judge(FakeClient("garbage"), "m", cache).judge_context(ENTRY, CHUNKS)
    again = J.Judge(FakeClient(), "m", cache).judge_context(ENTRY, CHUNKS)
    assert not again.ok and again.cached


def test_pydantic_output_is_stored_as_plain_json(tmp_path):
    cache = J.DiskJudgeCache(tmp_path)
    out = J.Judge(FakeClient(J.ContextJudgement.model_validate(ctx_json())), "m", cache).judge_context(ENTRY, CHUNKS)
    assert out.ok and isinstance(out.raw, dict)
    assert not isinstance(out.raw, BaseModel)


# ---- generator vs judge family -----------------------------------------------------------------------------

@pytest.mark.parametrize("name,family", [
    ("openai/gpt-oss-120b", "gpt"), ("gpt-4o", "gpt"), ("llama-3.3-70b-versatile", "llama"),
    ("meta-llama/llama-4-scout-17b-16e-instruct", "llama"), ("qwen/qwen3-32b", "qwen"),
])
def test_model_family(name, family):
    assert J.model_family(name) == family


def test_same_family_is_refused_and_different_is_allowed():
    with pytest.raises(J.JudgeConfigError):
        J.check_different_family("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    J.check_different_family("openai/gpt-oss-120b", "llama-3.3-70b-versatile")


def test_default_config_judge_is_a_different_family_from_the_default_generator():
    from eval import config
    J.check_different_family(config.GENERATOR_MODEL_DEFAULT, config.JUDGE_MODEL)
