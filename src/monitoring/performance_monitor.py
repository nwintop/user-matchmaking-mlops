
import sqlite3
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss
)

DB_PATH = "data/predictions.db"


def evaluate_model():

    conn = sqlite3.connect(DB_PATH)

    try:
        df = pd.read_sql_query(
            """
            SELECT win_probability, actual_outcome
            FROM predictions
            WHERE actual_outcome IS NOT NULL
            """,
            conn
        )
    finally:
        conn.close()

    if len(df) < 2:
        print("Not enough completed matches to evaluate.")
        return

    y_true = df["actual_outcome"].astype(int)
    y_prob = df["win_probability"].astype(float)

    if not y_true.isin([0, 1]).all():
        raise ValueError("Invalid actual outcome values")

    if not y_prob.between(0, 1).all():
        raise ValueError("Invalid prediction probabilities")

    y_pred = (y_prob >= 0.5).astype(int)

    print("\n========== MODEL PERFORMANCE ==========")
    print("Completed matches:", len(df))
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(
        precision_score(y_true, y_pred, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_true, y_pred, zero_division=0), 4
    ))
    print("F1:", round(
        f1_score(y_true, y_pred, zero_division=0), 4
    ))

    if y_true.nunique() == 2:
        print("ROC-AUC:", round(roc_auc_score(y_true, y_prob), 4))
    else:
        print("ROC-AUC: unavailable (only one outcome class)")

    print("Log Loss:", round(log_loss(y_true, y_prob, labels=[0, 1]), 4))

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("\n========== MODEL QUALITY ALERT ==========")

    if accuracy < 0.70:
        print("CRITICAL: Model accuracy is below 70%")

    if f1 < 0.70:
        print("WARNING: Model F1 score is below 70%")

    if accuracy >= 0.70 and f1 >= 0.70:
        print("HEALTHY: Model performance is within thresholds")


if __name__ == "__main__":
    evaluate_model()
