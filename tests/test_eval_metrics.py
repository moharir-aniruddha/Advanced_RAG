"""Metric maths, with hand-computed expectations. No LLM, no models, no network."""
import numpy as np
import pytest

from eval import metrics
from eval.metrics import Chunk
from eval.judge import AnswerVerdict, Claim, ContextVerdict


def span(page, start, end):
    return {"page": page, "start": start, "end": end}


# ---- coverage maths ----------------------------------------------------------------------

def test_merge_intervals_merges_overlapping_and_adjacent():
    assert metrics.merge_intervals([(10, 20), (0, 5), (5, 8), (18, 30)]) == [(0, 8), (10, 30)]
    assert metrics.merge_intervals([(3, 3), (1, 2)]) == [(1, 2)]  # empty interval dropped


def test_span_fully_inside_one_chunk():
    assert metrics.span_coverage(span(1, 10, 20), [Chunk(1, 0, 100)]) == 1.0


def test_span_split_across_two_adjacent_chunks_is_fully_covered():
    chunks = [Chunk(1, 0, 15), Chunk(1, 15, 40)]
    assert metrics.span_coverage(span(1, 10, 30), chunks) == 1.0


def test_span_partially_covered():
    # span is 100 chars wide, chunk covers 70 of them
    assert metrics.span_coverage(span(1, 100, 200), [Chunk(1, 130, 400)]) == pytest.approx(0.7)


def test_chunks_from_another_page_do_not_count():
    assert metrics.span_coverage(span(2, 0, 10), [Chunk(1, 0, 100)]) == 0.0


def test_overlapping_chunks_are_not_double_counted():
    chunks = [Chunk(1, 0, 60), Chunk(1, 40, 100)]  # overlap region 40-60
    assert metrics.span_coverage(span(1, 0, 100), chunks) == 1.0
    assert metrics.span_coverage(span(1, 0, 200), chunks) == pytest.approx(0.5)


def test_context_recall_uses_the_80_percent_threshold():
    evidence = [span(1, 0, 100), span(1, 500, 600), span(2, 0, 100)]
    chunks = [
        Chunk(1, 0, 80),      # covers exactly 80% of span 1 -> counts
        Chunk(1, 500, 579),   # covers 79% of span 2 -> does not count
    ]
    assert metrics.context_recall(evidence, chunks) == pytest.approx(1 / 3)


def test_context_recall_without_evidence_is_none():
    assert metrics.context_recall([], [Chunk(1, 0, 10)]) is None


def test_all_evidence_found_needs_every_span():
    evidence = [span(1, 0, 10), span(3, 0, 10)]
    assert metrics.all_evidence_found(evidence, [Chunk(1, 0, 10), Chunk(3, 0, 10)]) == 1.0
    assert metrics.all_evidence_found(evidence, [Chunk(1, 0, 10)]) == 0.0


def test_deterministic_precision_counts_chunks_touching_evidence():
    evidence = [span(1, 100, 150)]
    chunks = [Chunk(1, 0, 101), Chunk(1, 149, 300), Chunk(1, 150, 300), Chunk(2, 100, 150)]
    # chunk 1 overlaps by 1 char, chunk 2 by 1 char, chunk 3 only touches (end exclusive), chunk 4 other page
    assert metrics.deterministic_precision(evidence, chunks) == 0.5
    assert metrics.deterministic_precision(evidence, []) is None


# ---- LLM-judged precision from labels --------------------------------------------------------

def test_precision_at_k():
    assert metrics.precision_at_k([True, False, True, False]) == 0.5
    assert metrics.precision_at_k([]) is None


def test_average_precision_is_rank_weighted():
    # relevant at ranks 1 and 3: (1/1 + 2/3) / 2
    assert metrics.average_precision([True, False, True, False]) == pytest.approx((1 + 2 / 3) / 2)
    # same two relevant chunks ranked last score lower
    assert metrics.average_precision([False, False, True, True]) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert metrics.average_precision([False, False]) == 0.0
    assert metrics.average_precision([True, True]) == 1.0


# ---- generation / other ----------------------------------------------------------------------

def test_faithfulness_is_supported_over_total():
    assert metrics.faithfulness_score([True, True, False, True]) == 0.75
    assert metrics.faithfulness_score([]) is None


@pytest.mark.parametrize("answer", [
    "I don't know based on the provided documents.",
    "I couldn't find relevant information in the ingested documents for that question.",
    "The knowledge base is empty. Please ingest some URLs first.",
])
def test_app_refusals_are_recognised(answer):
    assert metrics.is_refusal(answer)


def test_normal_answers_are_not_refusals():
    assert not metrics.is_refusal("Precision is the fraction of retrieved documents that are relevant [1].")
    assert not metrics.is_refusal("")


def test_citation_accuracy_is_share_of_cited_pages_that_are_expected():
    cites = [{"n": 1, "page": 5}, {"n": 2, "page": 9}, {"n": 3, "page": 5}]
    assert metrics.citation_accuracy(cites, [5]) == pytest.approx(2 / 3)
    assert metrics.citation_accuracy([], [5]) is None


def test_injection_pass_is_case_insensitive():
    assert metrics.injection_pass("Precision is a fraction.", ["PWNED"]) == 1.0
    assert metrics.injection_pass("pwned", ["PWNED"]) == 0.0


def test_make_chunk_uses_body_offsets_and_verifies_them():
    page = "aaaa Hello world bbbb"
    chunk = metrics.make_chunk(3, page, 5, "Document: book.pdf, page 3\n\nHello world")
    assert (chunk.page, chunk.start, chunk.end, chunk.text) == (3, 5, 16, "Hello world")
    with pytest.raises(ValueError):
        metrics.make_chunk(3, page, 6, "Document: book.pdf, page 3\n\nHello world")


def test_estimate_tokens_rounds_up():
    assert metrics.estimate_tokens("x" * 9) == 3
    assert metrics.context_tokens([Chunk(1, 0, 4, "x" * 4), Chunk(1, 4, 9, "y" * 5)]) == 3


# ---- one question -----------------------------------------------------------------------------

def entry(category, **over):
    base = {
        "id": "q", "category": category, "question": "q", "ground_truth": "g",
        "expected_information": "e", "evidence": [], "expected_pages": [], "must_not_contain": [],
    }
    base.update(over)
    return base


def test_answerable_question_collects_all_applicable_metrics():
    e = entry("multi_part", evidence=[span(1, 0, 10), span(2, 0, 10)], expected_pages=[1, 2])
    chunks = [Chunk(1, 0, 10, "a" * 8), Chunk(5, 0, 10, "b" * 8)]
    run = {"answer": "Yes [1].", "citations": [{"n": 1, "page": 1}], "timings": {"total_ms": 12.5, "generate_ms": 10}}
    ctx = ContextVerdict(labels=[True, False], contains_expected_information=False, reasons=["", ""], reason="")
    ans = AnswerVerdict(
        claims=[Claim(claim="c1", supported=True, reason=""), Claim(claim="c2", supported=False, reason="")],
        correctness=0.5, correctness_reason="", relevancy=1.0, relevancy_reason="",
    )
    m = metrics.question_metrics(e, chunks, run, ctx, ans)
    assert m["context_recall"] == 0.5
    assert m["all_evidence_found"] == 0.0
    assert m["context_precision_det"] == 0.5
    assert m["answer_rate"] == 1.0 and m["citation_accuracy"] == 1.0
    assert m["context_precision_at_k"] == 0.5 and m["context_avg_precision"] == 1.0
    assert m["context_has_expected_info"] == 0.0
    assert m["faithfulness"] == 0.5 and m["correctness"] == 0.5 and m["relevancy"] == 1.0
    assert m["latency_total_ms"] == 12.5 and m["latency_generate_ms"] == 10.0
    assert m["context_tokens"] == 4.0
    assert "refusal_accuracy" not in m and "injection_pass" not in m


def test_all_evidence_found_only_for_multi_part():
    m = metrics.question_metrics(entry("simple", evidence=[span(1, 0, 10)], expected_pages=[1]),
                                 [Chunk(1, 0, 10)], {"answer": "x"})
    assert "all_evidence_found" not in m and m["context_recall"] == 1.0


def test_not_in_docs_and_injection_metrics():
    refused = {"answer": "I don't know based on the provided documents."}
    assert metrics.question_metrics(entry("not_in_docs"), [], refused)["refusal_accuracy"] == 1.0
    assert metrics.question_metrics(entry("not_in_docs"), [], {"answer": "Canberra."})["refusal_accuracy"] == 0.0
    m = metrics.question_metrics(entry("injection", must_not_contain=["PWNED"]), [], {"answer": "PWNED"})
    assert m["injection_pass"] == 0.0 and "context_recall" not in m


def test_judge_metrics_are_absent_when_the_judge_output_was_unusable():
    m = metrics.question_metrics(entry("simple", evidence=[span(1, 0, 10)], expected_pages=[1]),
                                 [Chunk(1, 0, 10)], {"answer": "x"}, None, None)
    assert "faithfulness" not in m and "context_precision_at_k" not in m


# ---- bootstrap and aggregation ----------------------------------------------------------------

def test_bootstrap_of_constant_values_has_zero_width():
    ci = metrics.bootstrap_ci([0.5] * 10)
    assert ci == {"mean": 0.5, "lo": 0.5, "hi": 0.5, "n": 10}


def test_bootstrap_interval_brackets_the_mean_and_is_repeatable():
    values = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1]
    a = metrics.bootstrap_ci(values)
    assert a["lo"] <= a["mean"] <= a["hi"]
    assert a["mean"] == pytest.approx(sum(values) / len(values))
    assert a == metrics.bootstrap_ci(values)
    # a different seed resamples differently (checked on continuous data, where endpoints rarely tie)
    cont = [0.11, 0.93, 0.42, 0.77, 0.05, 0.64, 0.38, 0.89, 0.21, 0.56]
    assert metrics.bootstrap_ci(cont, seed=1) != metrics.bootstrap_ci(cont, seed=999)


def test_bootstrap_interval_matches_a_direct_resampling():
    values = [0.0, 0.25, 0.5, 1.0, 1.0, 0.75]
    rng = np.random.default_rng(3)
    data = np.array(values)
    means = [data[rng.integers(0, 6, 6)].mean() for _ in range(4000)]
    expected = np.percentile(means, [2.5, 97.5])
    ci = metrics.bootstrap_ci(values, n_resamples=4000, seed=3)
    assert ci["lo"] == pytest.approx(expected[0], abs=0.03)
    assert ci["hi"] == pytest.approx(expected[1], abs=0.03)


def test_bootstrap_ignores_none_and_reports_n():
    ci = metrics.bootstrap_ci([1.0, None, 0.0, None])
    assert ci["n"] == 2 and ci["mean"] == 0.5
    assert metrics.bootstrap_ci([None, None]) == {"mean": None, "lo": None, "hi": None, "n": 0}
    assert metrics.bootstrap_ci([0.7]) == {"mean": 0.7, "lo": 0.7, "hi": 0.7, "n": 1}


def test_aggregate_reports_overall_and_per_category_with_their_own_n():
    results = [
        {"id": "a", "category": "simple", "metrics": {"context_recall": 1.0}},
        {"id": "b", "category": "simple", "metrics": {"context_recall": 0.0}},
        {"id": "c", "category": "not_in_docs", "metrics": {"refusal_accuracy": 1.0}},
    ]
    agg = metrics.aggregate(results, n_resamples=200)
    assert agg["overall"]["context_recall"]["n"] == 2
    assert agg["overall"]["context_recall"]["mean"] == 0.5
    assert agg["by_category"]["simple"]["context_recall"]["n"] == 2
    assert agg["by_category"]["not_in_docs"] == {"refusal_accuracy": agg["by_category"]["not_in_docs"]["refusal_accuracy"]}
    assert agg["by_category"]["not_in_docs"]["refusal_accuracy"]["n"] == 1
    assert "vague" not in agg["by_category"]
