"""Retrieval metrics over character spans. Pure functions, no models."""
import random

from eval.configs import HIT_COVERAGE

# A span is (source, start, end) in the page text.


def merge(spans):
    """Joins overlapping or touching spans from the same source."""
    merged = []
    for source, start, end in sorted(spans):
        if merged and merged[-1][0] == source and start <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], end)
        else:
            merged.append([source, start, end])
    return [tuple(s) for s in merged]


def coverage(evidence, spans) -> float:
    """Share of the evidence span covered by the retrieved spans."""
    source, start, end = evidence
    covered = sum(max(0, min(end, e) - max(start, s)) for src, s, e in merge(spans) if src == source)
    return covered / (end - start)


def is_found(evidence, spans) -> bool:
    return coverage(evidence, spans) >= HIT_COVERAGE


def score_question(evidence, groups) -> dict:
    """`groups` is the ranked retrieval: one list of spans per hit."""
    spans = [s for g in groups for s in g]
    found = [is_found(e, spans) for e in evidence]
    first = 0
    seen = []
    for rank, group in enumerate(groups, start=1):
        seen += group
        if any(is_found(e, seen) for e in evidence):
            first = rank
            break
    return {
        "recall": sum(found) / len(found),
        "all_found": float(all(found)),
        "hit": float(any(found)),
        "mrr": 1 / first if first else 0.0,
        "coverage": sum(coverage(e, spans) for e in evidence) / len(evidence),
        "source_recall": len({e[0] for e in evidence} & {s[0] for s in spans})
        / len({e[0] for e in evidence}),
    }


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def bootstrap_interval(differences, samples=5000, seed=0):
    """95% interval of the mean of per-question differences. Resamples whole
    questions, since evidence strings of one question are correlated."""
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(mean(rng.choices(differences, k=n)) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
