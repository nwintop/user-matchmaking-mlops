
import json

import numpy as np
import pandas as pd

from src.monitoring.db import connect
from src.monitoring.drift_detector import calculate_psi
from src.monitoring.metrics import (
    MATCHMAKING_FEATURE_PSI,
    MATCHMAKING_FEATURE_DRIFT_STATUS,
    MATCHMAKING_DRIFT_SAMPLE_COUNT,
    MATCHMAKING_RETRAINING_DECISION,
)

TRAINING_DATA = "data/processed/training_data.csv"
MIN_PRODUCTION_SAMPLES = 100

FEATURE_COLUMNS = [
    "elo_difference",
    "win_rate_difference",
    "recent_win_rate_difference",
    "experience_difference",
    "score_difference",
    "quit_rate_difference",
]


def compute_drift():
    training_df = pd.read_csv(TRAINING_DATA)

    with connect() as conn:
        rows = conn.execute("""
            SELECT features_json
            FROM predictions
            WHERE features_json IS NOT NULL
        """).fetchall()

    records = []

    for (features_json,) in rows:
        try:
            record = json.loads(features_json)

            if isinstance(record, dict):
                records.append(record)

        except (TypeError, json.JSONDecodeError):
            continue

    production_df = pd.DataFrame(records)

    results = {}

    for feature in FEATURE_COLUMNS:

        if feature not in training_df.columns:
            raise ValueError(
                f"Training feature missing: {feature}"
            )

        # Read production feature values
        if feature not in production_df.columns:
            actual = pd.Series(dtype=float)
        else:
            actual = pd.to_numeric(
                production_df[feature],
                errors="coerce"
            )

        actual = actual.dropna()

        # Remove infinity and invalid values
        actual = actual[
            np.isfinite(actual.to_numpy(dtype=float))
        ]

        sample_count = len(actual)

        # Insufficient production observations
        if sample_count < MIN_PRODUCTION_SAMPLES:

            results[feature] = {
                "psi": None,
                "status": "INSUFFICIENT_DATA",
                "sample_count": sample_count,
            }

            continue

        # Calculate PSI
        psi = calculate_psi(
            training_df[feature],
            actual
        )

        # Determine drift status
        if psi < 0.10:
            status_name = "STABLE"

        elif psi < 0.25:
            status_name = "WARNING"

        else:
            status_name = "CRITICAL"

        results[feature] = {
            "psi": psi,
            "status": status_name,
            "sample_count": sample_count,
        }

    return results


DRIFT_STATUS_VALUES = {
    "STABLE": 0,
    "WARNING": 1,
    "CRITICAL": 2,
    "INSUFFICIENT_DATA": 3,
}

DECISION_VALUES = {
    "NO_ACTION": 0,
    "MONITOR": 1,
    "RETRAINING_EVALUATION_REQUIRED": 2,
    "INSUFFICIENT_DATA": 3,
}


def publish_drift_metrics(results, decision):
    """Expose a stored drift run as Prometheus gauges."""
    for feature, result in results.items():
        MATCHMAKING_DRIFT_SAMPLE_COUNT.labels(
            feature=feature
        ).set(result["sample_count"])

        MATCHMAKING_FEATURE_DRIFT_STATUS.labels(
            feature=feature
        ).set(DRIFT_STATUS_VALUES[result["status"]])

        if result["psi"] is not None:
            MATCHMAKING_FEATURE_PSI.labels(feature=feature).set(result["psi"])
        else:
            try:
                MATCHMAKING_FEATURE_PSI.remove(feature)
            except KeyError:
                pass

    MATCHMAKING_RETRAINING_DECISION.set(DECISION_VALUES[decision])
