import pytest
from pydantic import BaseModel

from eval import configs, llm
from eval.corpus import find_spans
from eval.questions import check_entry, split_holdout

PAGES = {"u": "The fort was built\nin 1656 by the king. The king left. aaa"}


def entry(**changes):
    base = {"category": "simple", "question": "When?", "reference_answer": "1656",
            "evidence": [{"source": "u", "text": "built in 1656"}]}
    return {**base, **changes}


def test_evidence_matches_across_line_breaks_and_gets_offsets():
    problems, evidence = check_entry(entry(), PAGES)

    assert problems == []
    assert PAGES["u"][evidence[0]["start"]:evidence[0]["end"]] == "built\nin 1656"


@pytest.mark.parametrize("text", ["king", "never written", "aa"])
def test_evidence_must_occur_exactly_once(text):
    problems, _ = check_entry(entry(evidence=[{"source": "u", "text": text}]), PAGES)

    assert any("exactly 1" in p for p in problems)


def test_lookalike_hyphens_and_quotes_match_the_page_text():
    text = "a fine-tuned model\u2019s output"

    assert find_spans("fine\u2011tuned model's", text) == [(2, 20)]


def test_empty_evidence_matches_nothing():
    assert find_spans("  ", PAGES["u"]) == []


def test_split_is_stratified_disjoint_and_repeatable():
    entries = [{"id": f"{c}-{i:02d}", "category": c}
               for c, sizes in configs.QUESTION_COUNTS.items() for i in range(sum(sizes) + 2)]

    tuning, holdout = split_holdout(entries)

    assert len(holdout) == sum(h for _, h in configs.QUESTION_COUNTS.values())
    assert len(tuning) == sum(t for t, _ in configs.QUESTION_COUNTS.values())
    assert not {e["id"] for e in tuning} & {e["id"] for e in holdout}
    assert split_holdout(entries[::-1]) == (tuning, holdout)


def test_split_refuses_a_short_category():
    with pytest.raises(ValueError, match="simple"):
        split_holdout([])


class Answer(BaseModel):
    text: str


def test_daily_cap_stops_before_any_call(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "LLM_DIR", tmp_path)
    monkeypatch.setattr(configs, "MAX_REQUESTS_PER_DAY", 0)

    with pytest.raises(llm.QuotaReached):
        llm.CachedLLM("m", ledger=llm.Ledger(tmp_path / "ledger.json")).structured("p", Answer)
