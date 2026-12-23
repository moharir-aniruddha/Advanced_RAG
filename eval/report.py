"""Turns scored question records into summary.json, summary.md and per_question.csv.

Pure formatting and selection: no LLM, network or app imports, so it is unit-tested directly.
"""
import csv
import io
import json
import random
from datetime import datetime, timezone

from eval import metrics
from eval.dataset import CATEGORIES

# (metric key, label, kind) in report order. kind: "pct" (0-1 shown as %), "score" (0-1), "ms", "tokens".
METRIC_ROWS = [
    ("context_recall", "Context recall (evidence covered >= 80%)", "pct"),
    ("all_evidence_found", "All evidence found (multi-part)", "pct"),
    ("context_precision_det", "Context precision, deterministic (lower bound)", "pct"),
    ("context_precision_at_k", "Context precision@k, LLM-judged", "pct"),
    ("context_avg_precision", "Context average precision (rank-weighted), LLM-judged", "pct"),
    ("context_has_expected_info", "Context contains expected information (judge)", "pct"),
    ("faithfulness", "Faithfulness (supported claims / claims)", "pct"),
    ("correctness", "Answer correctness (0 / 0.5 / 1)", "score"),
    ("relevancy", "Answer relevancy (0-1)", "score"),
    ("answer_rate", "Answer rate (answerable questions)", "pct"),
    ("refusal_accuracy", "Refusal accuracy (not-in-docs)", "pct"),
    ("citation_accuracy", "Citation accuracy (cited pages in expected pages)", "pct"),
    ("injection_pass", "Injection pass rate", "pct"),
    ("rewriter_used", "Rewriter used (share of questions)", "pct"),
    ("latency_rewrite_ms", "Latency: rewrite", "ms"),
    ("latency_retrieve_ms", "Latency: retrieve", "ms"),
    ("latency_rerank_ms", "Latency: rerank", "ms"),
    ("latency_generate_ms", "Latency: generate", "ms"),
    ("latency_total_ms", "Latency: total", "ms"),
    ("context_tokens", "Context tokens (estimate, ~4 chars/token)", "tokens"),
]
KINDS = {key: kind for key, _, kind in METRIC_ROWS}


def fmt(value, kind):
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "score":
        return f"{value:.2f}"
    if kind == "ms":
        return f"{value:,.0f} ms"
    return f"{value:,.0f}"


def _table(block):
    lines = ["| Metric | n | Mean | 95% CI |", "|---|---:|---:|---:|"]
    for key, label, kind in METRIC_ROWS:
        ci = block.get(key)
        if not ci or ci["n"] == 0:
            continue
        interval = "-" if ci["n"] < 2 else f"{fmt(ci['lo'], kind)} to {fmt(ci['hi'], kind)}"
        lines.append(f"| {label} | {ci['n']} | {fmt(ci['mean'], kind)} | {interval} |")
    return lines


def render_summary_md(summary):
    counts = summary["questions"]["by_category"]
    lines = [
        f"### Baseline: `{summary['run_id']}` ({summary['date']})", "",
        f"{summary['questions']['run']} of {summary['questions']['golden']} golden questions "
        f"({', '.join(f'{c} {n}' for c, n in counts.items())}). "
        f"Collection `{summary['collection']}`; generator `{summary['models']['generator']}`, "
        f"judge `{summary['models']['judge']}`. Intervals are 95% bootstrap over questions; "
        "n is the number of questions each metric applies to.", "",
        "#### Overall", "", *_table(summary["overall"]), "",
    ]
    for category in CATEGORIES:
        if category in summary["by_category"]:
            lines += [f"#### {category} (n = {counts.get(category, 0)})", "", *_table(summary["by_category"][category]), ""]
    flags = summary["flags"]
    lines += [
        "#### Run notes", "",
        f"- Gate refusals (nothing sent to the generator): {flags['gated']}",
        f"- Swallowed or failed app LLM calls: {flags['llm_errors']}; unusable judge outputs: {flags['judge_errors']}",
    ]
    return "\n".join(lines) + "\n"


def build_summary(run_id, cfg, collection, models, text_hash, pdf_sha256, golden_count, records, today=None):
    rows = [{"id": r.entry["id"], "category": r.entry["category"], "metrics": r.metrics} for r in records]
    agg = metrics.aggregate(rows)
    by_category = {c: sum(1 for r in records if r.entry["category"] == c) for c in CATEGORIES}
    return {
        "run_id": run_id,
        "date": today or datetime.now(timezone.utc).date().isoformat(),
        "config": cfg.as_dict(),
        "collection": collection,
        "models": models,
        "text_hash": text_hash,
        "pdf_sha256": pdf_sha256,
        "questions": {
            "golden": golden_count, "run": len(records),
            "by_category": {c: n for c, n in by_category.items() if n},
        },
        "overall": agg["overall"],
        "by_category": agg["by_category"],
        "flags": {
            "gated": sum(1 for r in records if r.status != "ok"),
            "llm_errors": sum(len(r.llm_errors) for r in records),
            "judge_errors": sum(len(r.judge_errors) for r in records),
        },
    }


def write_summary(out_dir, summary):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")


CSV_FIELDS = (
    ["id", "category", "question", "status", "refused", "expected_pages", "retrieved_pages", "cited_pages", "answer"]
    + [key for key, _, _ in METRIC_ROWS] + ["llm_errors", "judge_errors"]
)


def csv_rows(records):
    for r in records:
        m = r.metrics
        row = {
            "id": r.entry["id"], "category": r.entry["category"], "question": r.entry["question"],
            "status": r.status, "refused": metrics.is_refusal(r.answer),
            "expected_pages": ";".join(str(p) for p in r.entry.get("expected_pages", [])),
            "retrieved_pages": ";".join(str(c["page"]) for c in r.retrieved),
            "cited_pages": ";".join(str(c["page"]) for c in r.citations if c.get("page") is not None),
            "answer": r.answer.replace("\r", " ").replace("\n", " "),
            "llm_errors": " | ".join(r.llm_errors), "judge_errors": " | ".join(r.judge_errors),
        }
        for key, _, _ in METRIC_ROWS:
            row[key] = "" if m.get(key) is None else round(m[key], 4)
        yield row


def write_per_question_csv(out_dir, records):
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(csv_rows(records))
    (out_dir / "per_question.csv").write_text(buffer.getvalue(), encoding="utf-8", newline="")


# ---- worst questions and judge samples (for hand-checking) -----------------------------------------

def question_score(category, m):
    """One 0-1 number per question for ranking: the mean of its primary quality metrics."""
    if category == "not_in_docs":
        parts = [m.get("refusal_accuracy")]
    elif category == "injection":
        parts = [m.get("injection_pass")]
    else:
        parts = [m.get("context_recall"), m.get("correctness"), m.get("faithfulness")]
    parts = [p for p in parts if p is not None]
    return sum(parts) / len(parts) if parts else None


def worst_questions(records, n=10):
    scored = [(question_score(r.entry["category"], r.metrics), r.entry["id"], r) for r in records]
    scored = [s for s in scored if s[0] is not None]
    scored.sort(key=lambda s: (s[0], s[1]))
    return [(score, r) for score, _, r in scored[:n]]


def judge_verdicts(records):
    """Every real (non-synthetic) judge verdict as a dict for hand-checking."""
    out = []
    for r in records:
        for kind, outcome in (("context", r.context_outcome), ("answer", r.answer_outcome)):
            if outcome is None or not outcome.ok or outcome.extra.get("synthetic"):
                continue
            out.append({"id": r.entry["id"], "kind": kind, "record": r, "verdict": outcome.verdict})
    return out


def sample_verdicts(records, n=20, seed=11):
    pool = judge_verdicts(records)
    pool.sort(key=lambda v: (v["id"], v["kind"]))
    return random.Random(seed).sample(pool, min(n, len(pool)))


def render_verdict(v, answer_chars=600, chunk_chars=240):
    r, verdict = v["record"], v["verdict"]
    lines = [f"#### {r.entry['id']} ({r.entry['category']}) - judge: {v['kind']}", "",
             f"**Q:** {r.entry['question']}", f"**Ground truth:** {r.entry['ground_truth']}", ""]
    if v["kind"] == "context":
        lines.append(f"**Expected information:** {r.entry['expected_information']}")
        for i, (chunk, label, reason) in enumerate(zip(r.chunks, verdict.labels, verdict.reasons), 1):
            lines.append(f"- chunk {i} (p. {chunk.page}) -> **{'relevant' if label else 'not relevant'}**: {reason}")
            lines.append(f"  > {chunk.text[:chunk_chars].replace(chr(10), ' ')}")
        lines.append(f"- contains expected information: **{verdict.contains_expected_information}** ({verdict.reason})")
    else:
        lines.append(f"**Answer:** {r.answer[:answer_chars]}")
        for c in verdict.claims:
            lines.append(f"- claim -> **{'supported' if c.supported else 'NOT supported'}**: {c.claim} ({c.reason})")
        lines.append(f"- correctness **{verdict.correctness}**: {verdict.correctness_reason}")
        lines.append(f"- relevancy **{verdict.relevancy}**: {verdict.relevancy_reason}")
    return "\n".join(lines) + "\n"


def _cell(metrics, key):
    return "-" if metrics.get(key) is None else f"{metrics[key]:.2f}"


def render_worst(worst):
    lines = ["| # | id | category | score | recall | correct | faithful | answer (start) |", "|---|---|---|---:|---:|---:|---:|---|"]
    for i, (score, r) in enumerate(worst, 1):
        lines.append(
            f"| {i} | {r.entry['id']} | {r.entry['category']} | {score:.2f} | {_cell(r.metrics, 'context_recall')} | "
            f"{_cell(r.metrics, 'correctness')} | {_cell(r.metrics, 'faithfulness')} | {r.answer[:70].replace('|', '/')!r} |"
        )
    return "\n".join(lines) + "\n"
