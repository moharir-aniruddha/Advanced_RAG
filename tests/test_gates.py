from eval import gates

ITEMS = [(v, True) for v in (4, 5, 6, 7, 8)] + [(v, False) for v in (-3, -2, -1, 0, 2)]


def test_rates_use_the_same_comparison_as_the_app():
    assert gates.rates(ITEMS, 4)["answer_rate"] == 1.0
    assert gates.rates(ITEMS, 2)["refusal_accuracy"] == 0.8


def test_threshold_lands_between_the_groups():
    assert 2 < gates.best_threshold(ITEMS) < 4


def test_cross_validation_judges_every_question_once():
    result = gates.cross_validate(ITEMS)

    assert len(result["thresholds"]) == 5
    assert result["answer_rate"] >= 0.8 and result["refusal_accuracy"] >= 0.8


def test_above_median():
    assert gates.above_median({"top_score": 9, "scores": [9, 3, 1]}) == 6
