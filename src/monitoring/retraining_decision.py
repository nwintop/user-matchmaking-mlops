import csv
from datetime import datetime, timezone
from pathlib import Path

DECISION_HISTORY = Path("data/retraining_decisions.csv")

MIN_PRODUCTION_SAMPLES = 100


def evaluate_retraining_decision(drift_results):

    if not drift_results:
        decision = "INSUFFICIENT_DATA"

    elif any(
        result["sample_count"] < MIN_PRODUCTION_SAMPLES
        or result["status"] == "INSUFFICIENT_DATA"
        for result in drift_results.values()
    ):
        decision = "INSUFFICIENT_DATA"

    elif any(
        result["status"] == "CRITICAL"
        for result in drift_results.values()
    ):
        decision = "RETRAINING_EVALUATION_REQUIRED"

    elif any(
        result["status"] == "WARNING"
        for result in drift_results.values()
    ):
        decision = "MONITOR"

    else:
        decision = "NO_ACTION"

    DECISION_HISTORY.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = DECISION_HISTORY.exists()

    with DECISION_HISTORY.open("a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["timestamp", "decision"]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "decision": decision,
        })

    return decision
