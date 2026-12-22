"""Daily-quota budgeting and the stratified subset. Pure Python."""
import pytest

from eval import budget
from eval.dataset import CATEGORIES, category_counts

GOLDEN = {"simple": 14, "multi_part": 14, "vague": 12, "not_in_docs": 20, "injection": 4}


def entries(counts=GOLDEN):
    return [{"id": f"{c}-{i:02d}", "category": c} for c, n in counts.items() for i in range(n)]


def test_default_limits_allow_40_questions_for_the_golden_set():
    assert budget.max_questions(40 / 64) == 40


def test_each_limit_can_be_the_binding_one():
    assert budget.max_questions(0.6, app_requests=50, app_tokens=10**9, judge_requests=10**9, safety=1.0) == 25
    assert budget.max_questions(0.6, app_requests=10**9, app_tokens=70_000, judge_requests=10**9, safety=1.0) == 20
    # judge: 2 calls per answerable question, 60% answerable -> 1.2 per question
    assert budget.max_questions(0.6, app_requests=10**9, app_tokens=10**9, judge_requests=60, safety=1.0) == 50


def test_quota_never_returns_zero():
    assert budget.max_questions(1.0, app_requests=1, safety=0.1) == 1


def test_quotas_sum_to_n_and_follow_proportions():
    q = budget.stratified_quotas(GOLDEN, 40)
    assert sum(q.values()) == 40
    assert q == {"simple": 9, "multi_part": 9, "vague": 8, "not_in_docs": 12, "injection": 2}


@pytest.mark.parametrize("n", [5, 8, 20, 40, 64])
def test_every_category_keeps_at_least_one_question(n):
    q = budget.stratified_quotas(GOLDEN, n)
    assert sum(q.values()) == n
    assert all(q[c] >= 1 for c in CATEGORIES)
    assert all(q[c] <= GOLDEN[c] for c in CATEGORIES)


def test_too_small_a_budget_for_all_categories_is_an_error():
    with pytest.raises(ValueError):
        budget.stratified_quotas(GOLDEN, 4)


def test_asking_for_more_than_exist_returns_everything():
    assert budget.stratified_quotas(GOLDEN, 500) == GOLDEN


def test_subset_is_stratified_deterministic_and_order_independent():
    rows = entries()
    subset = budget.select_subset(rows, 40)
    assert category_counts(subset) == budget.stratified_quotas(GOLDEN, 40)
    ids = sorted(e["id"] for e in subset)
    assert ids == sorted(e["id"] for e in budget.select_subset(list(reversed(rows)), 40))
    assert ids != sorted(e["id"] for e in budget.select_subset(rows, 40, seed=1))


def test_plan_reports_the_calls_it_will_spend():
    p = budget.plan(entries())
    assert p["questions"] == 40 and p["of"] == 64
    assert p["app_calls_max"] == 80
    answerable = p["by_category"]["simple"] + p["by_category"]["multi_part"] + p["by_category"]["vague"]
    assert p["judge_calls"] == 2 * answerable == 52
