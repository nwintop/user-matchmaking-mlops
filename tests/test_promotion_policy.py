import pytest

from src.models.promotion_policy import validate_challenger


CHAMPION = {
    "accuracy": 0.80,
    "precision": 0.80,
    "recall": 0.80,
    "f1_score": 0.80,
    "roc_auc": 0.85,
}

GOOD_CHALLENGER = {
    "accuracy": 0.82,
    "precision": 0.81,
    "recall": 0.82,
    "f1_score": 0.82,
    "roc_auc": 0.87,
}


def test_good_challenger_passes():
    assert validate_challenger(
        GOOD_CHALLENGER, CHAMPION
    ) is True


def test_missing_metric_is_rejected():
    challenger = GOOD_CHALLENGER.copy()
    del challenger["f1_score"]

    with pytest.raises(ValueError, match="metric missing"):
        validate_challenger(challenger, CHAMPION)


def test_metric_below_threshold_is_rejected():
    challenger = GOOD_CHALLENGER.copy()
    challenger["accuracy"] = 0.60

    with pytest.raises(ValueError, match="below threshold"):
        validate_challenger(challenger, CHAMPION)


def test_f1_not_better_than_champion_is_rejected():
    challenger = GOOD_CHALLENGER.copy()
    challenger["f1_score"] = CHAMPION["f1_score"]

    with pytest.raises(ValueError, match="F1"):
        validate_challenger(challenger, CHAMPION)


def test_roc_auc_worse_than_champion_is_rejected():
    challenger = GOOD_CHALLENGER.copy()
    challenger["roc_auc"] = 0.80

    with pytest.raises(ValueError, match="ROC-AUC"):
        validate_challenger(challenger, CHAMPION)
