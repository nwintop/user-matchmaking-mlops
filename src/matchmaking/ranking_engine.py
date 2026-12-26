import os
from pathlib import Path

import joblib
import pandas as pd


class MatchmakingEngine:

    def __init__(self):
        self.model_name = os.getenv("MODEL_NAME", "MatchmakingModel")
        self.model_version = os.getenv("MODEL_VERSION", "1")

        model_path = Path(
            os.getenv(
                "MODEL_PATH",
                str(
                    Path(__file__).resolve().parents[2]
                    / "models"
                    / "matchmaking_model.pkl"
                )
            )
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        self.model = joblib.load(model_path)

        print(
            f"Loaded model: {self.model_name}, "
            f"version: {self.model_version}, "
            f"path: {model_path}"
        )

    def build_features(self, player_a, player_b):
        return pd.DataFrame([{
            "elo_difference": (
                player_a["elo_rating"] - player_b["elo_rating"]
            ),
            "win_rate_difference": (
                player_a["win_rate"] - player_b["win_rate"]
            ),
            "recent_win_rate_difference": (
                player_a["recent_win_rate"] - player_b["recent_win_rate"]
            ),
            "experience_difference": (
                player_a["games_played"] - player_b["games_played"]
            ),
            "score_difference": (
                player_a["avg_score"] - player_b["avg_score"]
            ),
            "quit_rate_difference": (
                player_a["quit_rate"] - player_b["quit_rate"]
            )
        }])

    def predict_win_probability(self, player_a, player_b):
        features = self.build_features(player_a, player_b)
        probability = self.model.predict_proba(features)[0][1]
        return probability

    def select_opponent(self, player_a, candidates):
        if not candidates:
            raise ValueError("No candidates available")

        results = []

        for candidate in candidates:
            probability = self.predict_win_probability(
                player_a,
                candidate
            )

            fairness_score = abs(probability - 0.5)

            results.append({
                "player_id": candidate["player_id"],
                "win_probability": probability,
                "fairness_score": fairness_score
            })

        results.sort(key=lambda x: x["fairness_score"])
        return results[0]
