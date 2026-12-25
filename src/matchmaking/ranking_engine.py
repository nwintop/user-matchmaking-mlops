
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd


class MatchmakingEngine:

    def __init__(self, model_path="models/matchmaking_model.pkl"):

        model_uri = os.getenv("MODEL_URI")

        if model_uri:
            mlflow.set_tracking_uri(
                os.getenv(
                    "MLFLOW_TRACKING_URI",
                    "http://127.0.0.1:5000"
                )
            )

            self.model = mlflow.sklearn.load_model(model_uri)
            print(f"Loaded model from MLflow: {model_uri}")

        else:
            self.model = joblib.load(model_path)
            print(f"Loaded local model: {model_path}")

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
