

import pandas as pd

from src.monitoring.db import connect
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.monitoring.metrics import (
    MATCHMAKING_MODEL_ACCURACY,
    MATCHMAKING_MODEL_PRECISION,
    MATCHMAKING_MODEL_RECALL,
    MATCHMAKING_MODEL_F1,
    MATCHMAKING_MODEL_ROC_AUC,
    MATCHMAKING_MODEL_LABELLED_SAMPLES,
)


MIN_LABELLED_SAMPLES = 30


def refresh_model_performance_metrics():

    with connect() as conn:
        rows = conn.execute("""
            SELECT win_probability, actual_outcome, model_version
            FROM predictions
            WHERE actual_outcome IS NOT NULL
        """).fetchall()

    df = pd.DataFrame(
        rows,
        columns=["win_probability", "actual_outcome", "model_version"],
    )

    if df.empty:
        return

    df["model_version"] = (
        df["model_version"].fillna("unknown").astype(str)
    )

    for version, version_df in df.groupby("model_version"):

        sample_count = len(version_df)

        MATCHMAKING_MODEL_LABELLED_SAMPLES.labels(
            model_version=version
        ).set(sample_count)

        if sample_count < MIN_LABELLED_SAMPLES:
            continue

        y_true = version_df["actual_outcome"].astype(int)
        y_prob = version_df["win_probability"].astype(float)

        if not y_true.isin([0, 1]).all():
            raise ValueError("Invalid actual outcomes")

        if not y_prob.between(0, 1).all():
            raise ValueError("Invalid prediction probabilities")

        y_pred = (y_prob >= 0.5).astype(int)

        MATCHMAKING_MODEL_ACCURACY.labels(
            model_version=version
        ).set(accuracy_score(y_true, y_pred))

        MATCHMAKING_MODEL_PRECISION.labels(
            model_version=version
        ).set(
            precision_score(y_true, y_pred, zero_division=0)
        )

        MATCHMAKING_MODEL_RECALL.labels(
            model_version=version
        ).set(
            recall_score(y_true, y_pred, zero_division=0)
        )

        MATCHMAKING_MODEL_F1.labels(
            model_version=version
        ).set(
            f1_score(y_true, y_pred, zero_division=0)
        )

        if y_true.nunique() == 2:
            MATCHMAKING_MODEL_ROC_AUC.labels(
                model_version=version
            ).set(roc_auc_score(y_true, y_prob))
        else:
            MATCHMAKING_MODEL_ROC_AUC.remove(version)


if __name__ == "__main__":
    refresh_model_performance_metrics()
    print("Model performance metrics refreshed")
