"""Fits an evaluation run inside the daily Groq quotas.

A full run of the 64-question golden set would need about 128 generator calls and 80
judge calls, more than the 100 requests/day. Instead of changing anything else, the run
judges a fixed stratified subset: same seed every time (so configs stay comparable),
and every category keeps at least one question.
"""
import math
import random

from eval import config
from eval.dataset import ANSWERABLE, CATEGORIES, category_counts


def max_questions(
    answerable_share,
    app_requests=None,
    app_tokens=None,
    judge_requests=None,
    safety=None,
):
    """Largest number of questions one day's quota allows (the tightest of three limits)."""
    app_requests = config.DAILY_APP_REQUESTS if app_requests is None else app_requests
    app_tokens = config.DAILY_APP_TOKENS if app_tokens is None else app_tokens
    judge_requests = config.DAILY_JUDGE_REQUESTS if judge_requests is None else judge_requests
    safety = config.QUOTA_SAFETY if safety is None else safety

    by_app_requests = app_requests * safety / config.APP_CALLS_PER_QUESTION
    by_app_tokens = app_tokens * safety / config.APP_TOKENS_PER_QUESTION
    judge_per_question = config.JUDGE_CALLS_PER_ANSWERABLE * answerable_share
    by_judge = judge_requests * safety / judge_per_question if judge_per_question else math.inf
    return max(1, int(math.floor(min(by_app_requests, by_app_tokens, by_judge))))


def stratified_quotas(counts, n):
    """Largest-remainder quotas summing to min(n, total), at least 1 for each non-empty category."""
    total = sum(counts.values())
    n = min(n, total)
    present = [c for c in CATEGORIES if counts.get(c, 0) > 0]
    if n < len(present):
        raise ValueError(f"need at least {len(present)} questions to keep every category, got {n}")
    raw = {c: n * counts[c] / total for c in present}
    quotas = {c: min(counts[c], max(1, int(raw[c]))) for c in present}
    # Hand out the remaining slots by largest fractional remainder (ties: category order).
    while sum(quotas.values()) < n:
        candidates = [c for c in present if quotas[c] < counts[c]]
        best = max(candidates, key=lambda c: (raw[c] - quotas[c], -CATEGORIES.index(c)))
        quotas[best] += 1
    # The min-1 rule can overshoot; take back from the most over-allocated category.
    while sum(quotas.values()) > n:
        candidates = [c for c in present if quotas[c] > 1]
        worst = max(candidates, key=lambda c: (quotas[c] - raw[c], CATEGORIES.index(c)))
        quotas[worst] -= 1
    return {c: quotas.get(c, 0) for c in CATEGORIES}


def select_subset(entries, n, seed=None):
    """Deterministic stratified subset of `entries` (order of the input does not matter)."""
    seed = config.SUBSET_SEED if seed is None else seed
    quotas = stratified_quotas(category_counts(entries), n)
    rng = random.Random(seed)
    chosen = set()
    for category in CATEGORIES:
        ids = sorted(e["id"] for e in entries if e["category"] == category)
        chosen.update(rng.sample(ids, quotas[category]))
    return [e for e in entries if e["id"] in chosen]


def answerable_share(entries):
    if not entries:
        return 0.0
    return sum(1 for e in entries if e["category"] in ANSWERABLE) / len(entries)


def plan(entries):
    """Subset for today's quota plus the calls it will cost (upper bounds)."""
    n = max_questions(answerable_share(entries))
    subset = select_subset(entries, n)
    answerable = sum(1 for e in subset if e["category"] in ANSWERABLE)
    return {
        "questions": len(subset),
        "of": len(entries),
        "by_category": category_counts(subset),
        "app_calls_max": len(subset) * config.APP_CALLS_PER_QUESTION,
        "judge_calls": answerable * config.JUDGE_CALLS_PER_ANSWERABLE,
        "subset": subset,
    }
