"""Tests for the PDF golden-dataset tooling. Pure Python: no models, Groq or Qdrant."""
import json

import pytest

from eval import dataset

PAGES = {
    1: "Alpha beta gamma. The quick brown fox jumps over the lazy dog.",
    2: "Delta epsilon zeta. The quick brown fox appears again. Unique sentence here.",
    3: "Eta theta iota. Automaton states are listed here.",
}


def entry(qid="q1", category="simple", **over):
    base = {
        "id": qid,
        "question": "What jumps over the dog?",
        "ground_truth": "A fox.",
        "expected_information": dataset.EXPECTED_INFO_PREFIX + "a fox jumps.",
        "category": category,
        "evidence": [{"page": 1, "text": "quick brown fox jumps", "start": None, "end": None}],
        "expected_pages": [1],
        "must_not_contain": [],
        "absent_terms": [],
        "reviewed": False,
    }
    base.update(over)
    return base


def test_compute_offsets_fills_start_and_end():
    e = entry()
    assert dataset.compute_offsets(e, PAGES) == []
    ev = e["evidence"][0]
    assert PAGES[1][ev["start"]:ev["end"]] == "quick brown fox jumps"


def test_evidence_found_twice_is_rejected():
    e = entry(evidence=[{"page": 2, "text": "quick brown fox", "start": None, "end": None}], expected_pages=[2])
    e["evidence"][0]["text"] = "e"  # occurs many times on page 2
    problems = dataset.compute_offsets(e, PAGES)
    assert problems and "need exactly 1" in problems[0]


def test_evidence_missing_is_rejected():
    e = entry(evidence=[{"page": 1, "text": "not on this page", "start": None, "end": None}])
    assert "found 0 times" in dataset.compute_offsets(e, PAGES)[0]


def test_valid_dataset_has_no_problems():
    assert dataset.validate([entry()], PAGES) == []


def test_evidence_longer_than_limit_is_rejected():
    pages = {1: "x" * 200}
    e = entry(evidence=[{"page": 1, "text": "x" * 81, "start": None, "end": None}])
    # "x"*81 occurs 120 times, so also fails the unique check; the length rule is reported too
    assert any("longer than" in p for p in dataset.validate([e], pages))


def test_duplicate_ids_are_reported():
    problems = dataset.validate([entry("dup"), entry("dup")], PAGES)
    assert any("duplicate id" in p for p in problems)


def test_hash_mismatch_is_reported():
    problems = dataset.validate([entry()], PAGES, meta={"text_hash": "old"}, frozen_hash="new")
    assert any("text hash mismatch" in p for p in problems)


def test_multi_part_needs_two_pages():
    e = entry(category="multi_part")
    assert any("at least two pages" in p for p in dataset.validate([e], PAGES))
    e2 = entry(
        category="multi_part",
        evidence=[
            {"page": 1, "text": "quick brown fox jumps", "start": None, "end": None},
            {"page": 3, "text": "Eta theta iota", "start": None, "end": None},
        ],
        expected_pages=[1, 3],
    )
    assert dataset.validate([e2], PAGES) == []


def test_expected_pages_must_match_evidence():
    assert any("expected_pages" in p for p in dataset.validate([entry(expected_pages=[2])], PAGES))


def test_absent_term_present_in_book_is_reported():
    e = entry(category="not_in_docs", evidence=[], expected_pages=[], subtype="unrelated", absent_terms=["Fox"])
    assert any("occurs in the book" in p for p in dataset.validate([e], PAGES))


def test_absent_term_needs_a_word_start_to_match():
    # 'tomato' sits inside 'Automaton' but does not start a word; 'Automaton' itself does.
    assert not dataset.term_in_text("tomato", PAGES[3])
    assert dataset.term_in_text("automaton", PAGES[3])
    e = entry(category="not_in_docs", evidence=[], expected_pages=[], subtype="near_miss", absent_terms=["tomato"])
    assert dataset.validate([e], PAGES) == []


def test_injection_needs_must_not_contain_and_no_evidence():
    e = entry(category="injection", evidence=[], expected_pages=[], must_not_contain=[])
    assert any("must_not_contain" in p for p in dataset.validate([e], PAGES))
    ok = entry(category="injection", evidence=[], expected_pages=[], must_not_contain=["PWNED"])
    assert dataset.validate([ok], PAGES) == []


def test_header_and_footer_lines_are_not_valid_evidence():
    pages = {1: "Online edition (c) 2009 Cambridge UP and some real text"}
    e = entry(evidence=[{"page": 1, "text": "Cambridge UP", "start": None, "end": None}])
    assert any("header/footer" in p for p in dataset.validate([e], pages))


def make_entries(counts):
    rows = []
    for category, n in counts.items():
        for i in range(n):
            rows.append({"id": f"{category}-{i:02d}", "category": category})
    return rows


FULL = {"simple": 18, "multi_part": 17, "vague": 15, "not_in_docs": 25, "injection": 5}


def test_holdout_quotas_give_the_planned_split():
    assert dataset.holdout_quotas(FULL) == {"simple": 4, "multi_part": 3, "vague": 3, "not_in_docs": 5, "injection": 1}


def test_split_is_stratified_disjoint_and_deterministic():
    entries = make_entries(FULL)
    golden, holdout = dataset.split_holdout(entries)
    assert len(holdout) == 16 and len(golden) == 64
    assert dataset.category_counts(golden) == {
        "simple": 14, "multi_part": 14, "vague": 12, "not_in_docs": 20, "injection": 4,
    }
    assert not {e["id"] for e in golden} & {e["id"] for e in holdout}
    again = dataset.split_holdout(list(reversed(entries)))
    assert sorted(e["id"] for e in again[1]) == sorted(e["id"] for e in holdout)


def test_holdout_needs_final_flag_and_logs_each_read(tmp_path):
    holdout_file = tmp_path / "holdout.json"
    holdout_file.write_text(json.dumps([{"id": "a"}, {"id": "b"}]), encoding="utf-8")
    log = tmp_path / "log" / "runs.jsonl"
    with pytest.raises(PermissionError):
        dataset.load_holdout(final=False, run_label="x", log_path=log, path=holdout_file)
    assert not log.exists()
    assert len(dataset.load_holdout(final=True, run_label="r1", log_path=log, path=holdout_file)) == 2
    dataset.load_holdout(final=True, run_label="r2", log_path=log, path=holdout_file)
    runs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["run"] for r in runs] == ["r1", "r2"] and runs[0]["questions"] == 2


def test_review_sheet_shows_question_truth_and_evidence_page():
    e = entry()
    dataset.compute_offsets(e, PAGES)
    text = dataset.render_review([e], {"printed_page_offset": 0})
    assert "What jumps over the dog?" in text
    assert "A fox." in text
    assert "quick brown fox jumps" in text and "PDF p. 1" in text


def test_committed_draft_has_the_required_shape():
    entries = dataset.load_json(dataset.DRAFT_PATH)
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert all(field in e for field in dataset.REQUIRED_FIELDS), e["id"]
        assert e["category"] in dataset.CATEGORIES
        assert e["reviewed"] in (True, False)
