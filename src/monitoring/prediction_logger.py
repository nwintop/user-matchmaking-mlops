import os
import json
from datetime import datetime, timezone

from src.monitoring.db import connect, sql, using_postgres


class PredictionLogger:

    def __init__(self, db_path=None):
        self.db_path = db_path or os.getenv(
            "PREDICTION_DB_PATH",
            "data/predictions.db"
        )

        directory = os.path.dirname(self.db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        self.create_table()

    def create_table(self):
        id_type = (
            "BIGSERIAL PRIMARY KEY" if using_postgres()
            else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )

        with connect(self.db_path) as conn:
            if using_postgres():
                # Several pods may start at once
                conn.execute("SELECT pg_advisory_xact_lock(1)")

            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS predictions (
                    id {id_type},
                    player_id TEXT NOT NULL,
                    selected_opponent TEXT NOT NULL,
                    win_probability DOUBLE PRECISION NOT NULL,
                    fairness_score DOUBLE PRECISION NOT NULL,
                    created_at TEXT NOT NULL,
                    features_json TEXT,
                    actual_outcome INTEGER,
                    model_version TEXT
                )
            """)

            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS drift_runs (
                    id {id_type},
                    created_at TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    decision TEXT NOT NULL
                )
            """)

            # Upgrade SQLite files created by earlier versions
            if not using_postgres():
                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(predictions)"
                    ).fetchall()
                }

                for name, column_type in {
                    "features_json": "TEXT",
                    "actual_outcome": "INTEGER",
                    "model_version": "TEXT"
                }.items():
                    if name not in columns:
                        conn.execute(
                            f"ALTER TABLE predictions ADD COLUMN {name} {column_type}"
                        )

    def log_prediction(
        self,
        player_id,
        selected_opponent,
        win_probability,
        fairness_score,
        features=None,
        model_version=None
    ):
        with connect(self.db_path) as conn:
            conn.execute(sql("""
                INSERT INTO predictions (
                    player_id,
                    selected_opponent,
                    win_probability,
                    fairness_score,
                    created_at,
                    features_json,
                    model_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """), (
                player_id,
                selected_opponent,
                win_probability,
                fairness_score,
                datetime.now(timezone.utc).isoformat(),
                json.dumps(features) if features is not None else None,
                model_version
            ))

    def get_predictions(self, limit=100):
        with connect(self.db_path) as conn:

            cursor = conn.execute(sql("""
                SELECT *
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
            """), (limit,))

            names = [column[0] for column in cursor.description]
            rows = [dict(zip(names, row)) for row in cursor.fetchall()]

            return [
                {
                    **row,
                    "features": (
                        json.loads(row["features_json"])
                        if row["features_json"] else None
                    )
                }
                for row in rows
            ]

    def get_monitoring_metrics(self):
        with connect(self.db_path) as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*),
                    AVG(win_probability),
                    AVG(fairness_score),
                    MIN(fairness_score),
                    MAX(fairness_score)
                FROM predictions
            """).fetchone()

            return {
                "total_predictions": row[0],
                "avg_win_probability": row[1] or 0.0,
                "avg_fairness_score": row[2] or 0.0,
                "min_fairness_score": row[3] or 0.0,
                "max_fairness_score": row[4] or 0.0
            }

    def save_drift_run(self, results, decision):
        with connect(self.db_path) as conn:
            conn.execute(sql("""
                INSERT INTO drift_runs (created_at, results_json, decision)
                VALUES (?, ?, ?)
            """), (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(results),
                decision
            ))

    def latest_drift_run(self):
        with connect(self.db_path) as conn:
            row = conn.execute("""
                SELECT results_json, decision
                FROM drift_runs
                ORDER BY id DESC
                LIMIT 1
            """).fetchone()

        return (json.loads(row[0]), row[1]) if row else None
