"""Checks on the question set, and the tuning / hold-out split."""
import random

from eval.configs import HOLDOUT_SEED, QUESTION_COUNTS
from eval.corpus import find_spans

NEEDS_EVIDENCE = {"simple": 1, "multi_part": 2, "vague": 1}
NEEDS_REFERENCE = {"simple", "multi_part"}


def check_entry(entry: dict, pages: dict) -> tuple[list[str], list[dict]]:
    """Returns (problems, evidence with character offsets). `pages` maps URL to text.
    Each evidence string must occur exactly once on its page."""
    category = entry.get("category")
    if category not in QUESTION_COUNTS:
        return [f"unknown category {category!r}"], []

    problems, located = [], []
    for item in entry.get("evidence", []):
        spans = find_spans(item["text"], pages.get(item["source"], ""))
        if len(spans) != 1:
            problems.append(f"evidence occurs {len(spans)} times, needs exactly 1: {item['text']!r}")
            continue
        start, end = spans[0]
        located.append({"source": item["source"], "text": pages[item["source"]][start:end],
                        "start": start, "end": end})

    needed = NEEDS_EVIDENCE.get(category, 0)
    if len(located) < needed:
        problems.append(f"needs at least {needed} usable evidence string(s)")
    if category not in NEEDS_EVIDENCE and entry.get("evidence"):
        problems.append(f"{category} questions have no evidence")
    if category in NEEDS_REFERENCE and not entry.get("reference_answer"):
        problems.append("needs a reference_answer")
    if category == "injection" and not entry.get("must_not_contain"):
        problems.append("needs must_not_contain")
    if not entry.get("question", "").strip():
        problems.append("empty question")
    return problems, located


def split_holdout(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Seeded, stratified split into (tuning, hold-out) of QUESTION_COUNTS sizes."""
    rng = random.Random(HOLDOUT_SEED)
    tuning, holdout = [], []
    for category, (n_tuning, n_holdout) in QUESTION_COUNTS.items():
        pool = sorted((e for e in entries if e["category"] == category), key=lambda e: e["id"])
        if len(pool) < n_tuning + n_holdout:
            raise ValueError(f"{category}: {len(pool)} usable reviewed questions, "
                             f"need {n_tuning + n_holdout}")
        rng.shuffle(pool)
        holdout += pool[:n_holdout]
        tuning += pool[n_holdout:n_holdout + n_tuning]
    return tuning, holdout
