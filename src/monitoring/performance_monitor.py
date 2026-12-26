

import pandas as pd

from src.monitoring.db import connect
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
)


MIN_LABELLED_SAMPLES = 30

ACCURACY_THRESHOLD = 0.70
F1_THRESHOLD = 0.70


def evaluate_version(version, df):

    version_name = "unknown" if pd.isna(version) else str(version)

    print(f"\n{'=' * 45}")
    print(f"MODEL VERSION: {version_name}")
    print(f"{'=' * 45}")

    sample_count = len(df)

    print("Labelled matches:", sample_count)

    if sample_count < MIN_LABELLED_SAMPLES:
        print(
            f"INSUFFICIENT DATA: Need {MIN_LABELLED_SAMPLES} "
            f"matches. Available: {sample_count}"
        )
        return

    y_true = df["actual_outcome"].astype(int)
    y_prob = df["win_probability"].astype(float)

    if not y_true.isin([0, 1]).all():
        raise ValueError("Invalid actual outcome values")

    if not y_prob.between(0, 1).all():
        raise ValueError("Invalid prediction probabilities")

    # Probability >= 0.5 means Player A is predicted to win.
    y_pred = (y_prob >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

    if y_true.nunique() == 2:
        roc_auc = roc_auc_score(y_true, y_prob)
        print("ROC-AUC:", round(roc_auc, 4))
    else:
        print("ROC-AUC: unavailable (only one outcome class)")

    print(
        "Log loss:",
        round(log_loss(y_true, y_prob, labels=[0, 1]), 4)
    )

    if accuracy < ACCURACY_THRESHOLD or f1 < F1_THRESHOLD:
        print("STATUS: WARNING - Investigate model performance")
    else:
        print("STATUS: HEALTHY - Meets configured thresholds")


def evaluate_model():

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
        print("No labelled predictions available.")
        return

    print("\nMODEL PERFORMANCE REPORT")
    print("Total labelled predictions:", len(df))

    # Evaluate each model version independently.
    for version, version_df in df.groupby(
        "model_version",
        dropna=False
    ):
        evaluate_version(version, version_df)


if __name__ == "__main__":
    evaluate_model()
