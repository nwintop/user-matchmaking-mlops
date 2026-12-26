import pytest

from src.monitoring import retraining_decision


@pytest.fixture(autouse=True)
def isolate_decision_history(tmp_path, monkeypatch):
    monkeypatch.setattr(
        retraining_decision,
        "DECISION_HISTORY",
        tmp_path / "retraining_decisions.csv"
    )


def make_result(status, sample_count=150):
    return {
        "psi": 0.05,
        "status": status,
        "sample_count": sample_count,
    }


def test_insufficient_data_when_results_are_empty():
    result = retraining_decision.evaluate_retraining_decision({})
    assert result == "INSUFFICIENT_DATA"


def test_insufficient_data_when_sample_count_is_low():
    results = {
        "elo_difference": make_result("STABLE", 50)
    }

    result = retraining_decision.evaluate_retraining_decision(results)
    assert result == "INSUFFICIENT_DATA"


def test_critical_drift_requires_retraining_evaluation():
    results = {
        "elo_difference": make_result("CRITICAL")
    }

    result = retraining_decision.evaluate_retraining_decision(results)
    assert result == "RETRAINING_EVALUATION_REQUIRED"


def test_warning_drift_requires_monitoring():
    results = {
        "elo_difference": make_result("WARNING")
    }

    result = retraining_decision.evaluate_retraining_decision(results)
    assert result == "MONITOR"


def test_stable_drift_requires_no_action():
    results = {
        "elo_difference": make_result("STABLE")
    }

    result = retraining_decision.evaluate_retraining_decision(results)
    assert result == "NO_ACTION"
