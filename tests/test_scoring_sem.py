import pandas as pd
import pytest

from alpaca_eval.metrics.helpers import SCORING_RULES


@pytest.mark.parametrize("rule_name", ["zero_one", "absolute", "squared"])
def test_sem_uses_per_sample_scores(rule_name):
    rule = SCORING_RULES[rule_name]()
    predictions = [1, 0, 1.5, 2, 1.25, 1.75]
    targets = [2, 1.5, 2, 2, 1, 1.5]
    scores = pd.Series([rule.score([p], [t]) for p, t in zip(predictions, targets)])
    assert rule.score(predictions, targets) == pytest.approx(scores.mean())
    assert rule.sem(predictions, targets) == pytest.approx(scores.sem())
    shifted = pd.Series(predictions, index=range(10, 16))
    assert rule.sem(shifted, pd.Series(targets)) == pytest.approx(scores.sem())


@pytest.mark.parametrize("rule_name", ["zero_one", "absolute", "squared"])
def test_sem_requires_two_valid_scores(rule_name):
    rule = SCORING_RULES[rule_name]()
    assert pd.isna(rule.sem([1], [1]))
    assert pd.isna(rule.sem([1, float("nan")], [1, 2]))
    assert rule.sem([1, float("nan"), 1], [1, 2, 2]) == pytest.approx(0.5)


@pytest.mark.parametrize("rule_name", ["zero_one", "absolute", "squared"])
def test_sem_rejects_incomplete_pairs(rule_name):
    with pytest.raises(ValueError, match="same shape"):
        SCORING_RULES[rule_name]().sem([1, 2, 1], [1, 2])
