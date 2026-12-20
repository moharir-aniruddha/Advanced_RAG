"""When to refuse: rules over reranker scores, and how to grade them.

An item is (value, answerable). A rule answers when value >= threshold."""
import random

from eval.metrics import mean


def top_score(row) -> float:
    """What the app uses today: the best reranker score."""
    return row["top_score"]


def above_median(row) -> float:
    """How far the best score stands out from the other top-10 candidates."""
    scores = sorted(row["scores"])
    middle = len(scores) // 2
    median = scores[middle] if len(scores) % 2 else (scores[middle - 1] + scores[middle]) / 2
    return row["top_score"] - median


def rates(items, threshold) -> dict:
    answered = mean(value >= threshold for value, answerable in items if answerable)
    refused = mean(value < threshold for value, answerable in items if not answerable)
    return {"answer_rate": answered, "refusal_accuracy": refused, "balanced": (answered + refused) / 2}


def best_threshold(items) -> float:
    """Best balanced accuracy. Among equally good cut points, the middle one, so
    the choice does not sit right against a score it was fitted to."""
    values = sorted({value for value, _ in items})
    cuts = [values[0]] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1]
    scored = [(rates(items, cut)["balanced"], cut) for cut in cuts]
    top = max(score for score, _ in scored)
    tied = [cut for score, cut in scored if score == top]
    return tied[len(tied) // 2]


def cross_validate(items, folds=5, seed=0) -> dict:
    """Each question is judged by a threshold fitted without it."""
    rng = random.Random(seed)
    groups = [[] for _ in range(folds)]
    for answerable in (True, False):  # stratified
        same = [i for i in items if i[1] == answerable]
        rng.shuffle(same)
        for n, item in enumerate(same):
            groups[n % folds].append(item)
    outcomes, thresholds = [], []
    for k, held_out in enumerate(groups):
        threshold = best_threshold([i for j, g in enumerate(groups) if j != k for i in g])
        thresholds.append(threshold)
        outcomes += [(value >= threshold, answerable) for value, answerable in held_out]
    answered = mean(yes for yes, answerable in outcomes if answerable)
    refused = mean(not yes for yes, answerable in outcomes if not answerable)
    return {"answer_rate": answered, "refusal_accuracy": refused,
            "balanced": (answered + refused) / 2,
            "thresholds": [round(t, 2) for t in thresholds]}
