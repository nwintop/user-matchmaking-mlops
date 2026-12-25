import sqlite3


DB_PATH = "data/predictions.db"


def update_match_outcome(prediction_id, actual_outcome):

    if actual_outcome not in (0, 1):
        raise ValueError("actual_outcome must be 0 or 1")

    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE predictions
            SET actual_outcome = ?
            WHERE id = ?
            """,
            (actual_outcome, prediction_id)
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Prediction ID {prediction_id} not found"
            )

        conn.commit()

        print(
            f"Prediction {prediction_id}: "
            f"actual outcome updated to {actual_outcome}"
        )

    finally:
        conn.close()


if __name__ == "__main__":

    prediction_id = int(input("Enter prediction ID: "))
    actual_outcome = int(
        input("Enter actual outcome (1=Player A won, 0=lost): ")
    )

    update_match_outcome(prediction_id, actual_outcome)