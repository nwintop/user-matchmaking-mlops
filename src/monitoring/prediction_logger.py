import os
import json
import sqlite3
from datetime import datetime, timezone


class PredictionLogger:

    def __init__(self, db_path=None):
        self.db_path = db_path or os.getenv(
            "PREDICTION_DB_PATH",
            "data/predictions.db"
        )

        db_directory = os.path.dirname(self.db_path)

        if db_directory:
            os.makedirs(db_directory, exist_ok=True)

        self.create_table()

    def create_table(self):

        with sqlite3.connect(self.db_path) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    player_id TEXT NOT NULL,
                    selected_opponent TEXT NOT NULL,
                    win_probability REAL NOT NULL,
                    fairness_score REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    features_json TEXT
                )
            """)

            # Migrate existing SQLite databases
            columns = [
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(predictions)"
                ).fetchall()
            ]

            if "features_json" not in columns:
                connection.execute("""
                    ALTER TABLE predictions
                    ADD COLUMN features_json TEXT
                """)

    def log_prediction(
        self,
        player_id,
        selected_opponent,
        win_probability,
        fairness_score,
        features=None
    ):

        created_at = datetime.now(timezone.utc).isoformat()

        features_json = (
            json.dumps(features)
            if features is not None
            else None
        )

        with sqlite3.connect(self.db_path) as connection:

            connection.execute("""
                INSERT INTO predictions (
                    player_id,
                    selected_opponent,
                    win_probability,
                    fairness_score,
                    created_at,
                    features_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                player_id,
                selected_opponent,
                win_probability,
                fairness_score,
                created_at,
                features_json
            ))

    def get_predictions(self, limit=100):

        with sqlite3.connect(self.db_path) as connection:

            connection.row_factory = sqlite3.Row

            rows = connection.execute("""
                SELECT
                    id,
                    player_id,
                    selected_opponent,
                    win_probability,
                    fairness_score,
                    created_at,
                    features_json
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

            return [
                {
                    **dict(row),
                    "features": (
                        json.loads(row["features_json"])
                        if row["features_json"]
                        else None
                    )
                }
                for row in rows
            ]

    def get_monitoring_metrics(self):

        with sqlite3.connect(self.db_path) as connection:

            row = connection.execute("""
                SELECT
                    COUNT(*) AS total_predictions,
                    AVG(win_probability) AS avg_win_probability,
                    AVG(fairness_score) AS avg_fairness_score,
                    MIN(fairness_score) AS min_fairness_score,
                    MAX(fairness_score) AS max_fairness_score
                FROM predictions
            """).fetchone()

            return {
                "total_predictions": row[0],
                "avg_win_probability": row[1] or 0.0,
                "avg_fairness_score": row[2] or 0.0,
                "min_fairness_score": row[3] or 0.0,
                "max_fairness_score": row[4] or 0.0
            }