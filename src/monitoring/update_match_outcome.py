from src.monitoring.db import connect, sql
from src.monitoring.prediction_logger import PredictionLogger


def update_match_outcome(prediction_id, actual_outcome):

    if actual_outcome not in (0, 1):
        raise ValueError("actual_outcome must be 0 or 1")

    logger = PredictionLogger()

    with connect(logger.db_path) as conn:
        cursor = conn.execute(sql("""
            UPDATE predictions
            SET actual_outcome = ?
            WHERE id = ?
              AND actual_outcome IS NULL
        """), (actual_outcome, prediction_id))

        if cursor.rowcount == 0:
            raise ValueError(
                "Prediction not found or outcome already recorded"
            )

    print(f"Prediction {prediction_id} outcome recorded: {actual_outcome}")


if __name__ == "__main__":
    prediction_id = int(input("Prediction ID: "))
    actual_outcome = int(input("Actual outcome (1=A won, 0=A lost): "))
    update_match_outcome(prediction_id, actual_outcome)