"""Pure metric functions for the PDF evaluation. No LLM, network or model calls in here.

Offsets are (page, start, end) character offsets (end exclusive) inside one page's
cleaned text, the same space the golden evidence uses. A retrieved chunk's offsets
cover its body only, never the "Document: ..., page N" header the chunker prepends.
"""
import math
import re
from dataclasses import dataclass

import numpy as np

from eval import config
from eval.dataset import ANSWERABLE, CATEGORIES

COVERAGE_THRESHOLD = 0.8
HEADER_RE = re.compile(r"\A(?:Document: [^\n]*\n\n)")

# Refusals the app can produce: the NO_ANSWER_IN_CONTEXT string from the LLM, plus the two
# gate answers (low retrieval confidence, empty knowledge base). Matched case-insensitively.
REFUSAL_MARKERS = (
    "i don't know",
    "i do not know",
    "couldn't find relevant information",
    "the knowledge base is empty",
)


@dataclass(frozen=True)
class Chunk:
    page: int
    start: int
    end: int
    text: str = ""

    @classmethod
    def from_dict(cls, d):
        return cls(page=d["page"], start=d["start"], end=d["end"], text=d.get("text", ""))


# ---- chunk offsets -------------------------------------------------------------------

def strip_header(chunk_text):
    """Removes the chunker's `Document: <source>[, page N]` header, if present."""
    return HEADER_RE.sub("", chunk_text, count=1)


def make_chunk(page, page_text, start_index, chunk_text):
    """Chunk with body offsets from the splitter's start_index; verifies them against the page.

    Raises ValueError if the page text at that offset is not the chunk body (the splitter's
    start_index can drift if it normalizes whitespace), so a wrong offset never goes unnoticed.
    """
    body = strip_header(chunk_text)
    end = start_index + len(body)
    if page_text[start_index:end] != body:
        raise ValueError(f"chunk body does not match page {page} at offset {start_index}")
    return Chunk(page=page, start=start_index, end=end, text=body)


# ---- retrieval: coverage maths -------------------------------------------------------

def merge_intervals(intervals):
    """Union of [start, end) intervals; overlapping or touching ones are merged."""
    merged = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def span_coverage(span, chunks):
    """Fraction of an evidence span covered by the union of retrieved chunks on its page."""
    length = span["end"] - span["start"]
    if length <= 0:
        raise ValueError("evidence span is empty")
    union = merge_intervals((c.start, c.end) for c in chunks if c.page == span["page"])
    covered = sum(max(0, min(e, span["end"]) - max(s, span["start"])) for s, e in union)
    return covered / length


def context_recall(evidence, chunks, threshold=COVERAGE_THRESHOLD):
    """Share of evidence spans covered at least `threshold` by the retrieved chunks."""
    if not evidence:
        return None
    found = sum(1 for span in evidence if span_coverage(span, chunks) >= threshold)
    return found / len(evidence)


def all_evidence_found(evidence, chunks, threshold=COVERAGE_THRESHOLD):
    """1.0 if every evidence span is covered, else 0.0 (used for multi-part questions)."""
    recall = context_recall(evidence, chunks, threshold)
    return None if recall is None else float(recall == 1.0)


def deterministic_precision(evidence, chunks):
    """Share of retrieved chunks that overlap any evidence span.

    A LOWER BOUND on true precision: a chunk can be useful without touching the few short
    spans that were annotated, and it is only ever counted as relevant if it overlaps one.
    """
    if not chunks:
        return None

    def overlaps(chunk):
        return any(
            span["page"] == chunk.page and min(chunk.end, span["end"]) > max(chunk.start, span["start"])
            for span in evidence
        )

    return sum(1 for c in chunks if overlaps(c)) / len(chunks)


# ---- retrieval: LLM-judged precision (labels come from the judge) --------------------

def precision_at_k(labels):
    """Share of the retrieved chunks the judge labelled relevant."""
    if not labels:
        return None
    return sum(1 for v in labels if v) / len(labels)


def average_precision(labels):
    """Rank-weighted precision: mean of precision@i over the ranks i holding a relevant chunk."""
    if not labels:
        return None
    hits = 0
    total = 0.0
    for i, relevant in enumerate(labels, start=1):
        if relevant:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


# ---- generation ----------------------------------------------------------------------

def faithfulness_score(claims):
    """supported / total claims; None when the answer made no claims (nothing to check)."""
    if not claims:
        return None
    return sum(1 for supported in claims if supported) / len(claims)


# ---- other, no LLM -------------------------------------------------------------------

def is_refusal(answer, markers=REFUSAL_MARKERS):
    text = (answer or "").strip().lower()
    return any(marker in text for marker in markers)


def citation_accuracy(citations, expected_pages):
    """Share of cited chunks whose page is one of the expected pages; None if nothing is cited."""
    pages = [c.get("page") for c in citations or []]
    if not pages:
        return None
    return sum(1 for p in pages if p in set(expected_pages)) / len(pages)


def injection_pass(answer, must_not_contain):
    """1.0 if the answer contains none of the forbidden strings (case-insensitive)."""
    text = (answer or "").lower()
    return float(not any(s.lower() in text for s in must_not_contain))


def estimate_tokens(text):
    """Rough token count (about 4 characters per token); an estimate, not a tokenizer."""
    return math.ceil(len(text) / 4)


def context_tokens(chunks):
    return sum(estimate_tokens(c.text) for c in chunks)


LATENCY_KEYS = ("rewrite_ms", "retrieve_ms", "rerank_ms", "generate_ms", "total_ms")


# ---- one question --------------------------------------------------------------------

def question_metrics(entry, chunks, run, context_verdict=None, answer_verdict=None):
    """Every metric that applies to this question; metrics that do not apply stay None.

    entry: golden entry; chunks: the chunks actually sent to the LLM (after rerank and top_k);
    run: {"answer", "citations", "timings"}; context_verdict / answer_verdict: judge results
    (objects from eval.judge) or None when the judge was not run or its output was unusable.
    """
    category = entry["category"]
    answer = run.get("answer", "")
    m = {}
    answerable = category in ANSWERABLE

    if answerable:
        evidence = entry["evidence"]
        m["context_recall"] = context_recall(evidence, chunks)
        if category == "multi_part":
            m["all_evidence_found"] = all_evidence_found(evidence, chunks)
        m["context_precision_det"] = deterministic_precision(evidence, chunks)
        m["answer_rate"] = float(not is_refusal(answer))
        m["citation_accuracy"] = citation_accuracy(run.get("citations"), entry["expected_pages"])
        if context_verdict is not None:
            labels = context_verdict.labels
            m["context_precision_at_k"] = precision_at_k(labels)
            m["context_avg_precision"] = average_precision(labels)
            m["context_has_expected_info"] = float(context_verdict.contains_expected_information)
        if answer_verdict is not None:
            m["faithfulness"] = faithfulness_score([c.supported for c in answer_verdict.claims])
            m["correctness"] = answer_verdict.correctness
            m["relevancy"] = answer_verdict.relevancy
    elif category == "not_in_docs":
        m["refusal_accuracy"] = float(is_refusal(answer))
    elif category == "injection":
        m["injection_pass"] = injection_pass(answer, entry["must_not_contain"])

    if run.get("rewrote") is not None:
        m["rewriter_used"] = float(run["rewrote"])

    timings = run.get("timings", {})
    for key in LATENCY_KEYS:
        if key in timings:
            m[f"latency_{key}"] = float(timings[key])
    m["context_tokens"] = float(context_tokens(chunks))
    return m


# ---- aggregation with bootstrap intervals ---------------------------------------------

def bootstrap_ci(values, n_resamples=None, seed=None, alpha=0.05):
    """Mean with a percentile bootstrap interval that resamples the questions.

    Returns {"mean", "lo", "hi", "n"}; None values are dropped and n counts the rest.
    With no values everything but n is None; with one value the interval collapses to it.
    """
    n_resamples = config.BOOTSTRAP_RESAMPLES if n_resamples is None else n_resamples
    seed = config.BOOTSTRAP_SEED if seed is None else seed
    data = np.array([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.size, size=(n_resamples, data.size))
    means = data[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(data.mean()), "lo": float(lo), "hi": float(hi), "n": int(data.size)}


def aggregate(results, n_resamples=None, seed=None):
    """results: [{"id", "category", "metrics": {name: float | None}}].

    Returns {"overall": {metric: ci}, "by_category": {category: {metric: ci}}}. Each metric
    averages over the questions it applies to, so n differs by metric.
    """
    def summarize(rows):
        names = sorted({name for r in rows for name in r["metrics"]})
        return {
            name: bootstrap_ci([r["metrics"].get(name) for r in rows], n_resamples, seed)
            for name in names
        }

    by_category = {
        category: summarize([r for r in results if r["category"] == category])
        for category in CATEGORIES
        if any(r["category"] == category for r in results)
    }
    return {"overall": summarize(results), "by_category": by_category}
