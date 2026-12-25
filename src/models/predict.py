
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/matchmaking_model.pkl")

# Example Player A and Player B
player_a = {
    "elo_rating": 1800,
    "win_rate": 0.70,
    "recent_win_rate": 0.75,
    "games_played": 1000,
    "avg_score": 900,
    "quit_rate": 0.05
}

player_b = {
    "elo_rating": 1750,
    "win_rate": 0.65,
    "recent_win_rate": 0.68,
    "games_played": 800,
    "avg_score": 850,
    "quit_rate": 0.08
}

# Build features
features = {
    "elo_difference": player_a["elo_rating"] - player_b["elo_rating"],
    "win_rate_difference": player_a["win_rate"] - player_b["win_rate"],
    "recent_win_rate_difference": (
        player_a["recent_win_rate"] - player_b["recent_win_rate"]
    ),
    "experience_difference": (
        player_a["games_played"] - player_b["games_played"]
    ),
    "score_difference": player_a["avg_score"] - player_b["avg_score"],
    "quit_rate_difference": (
        player_a["quit_rate"] - player_b["quit_rate"]
    )
}

# Create DataFrame in model feature order
X = pd.DataFrame([features])

# Predict probability
probability_a = model.predict_proba(X)[0][1]
probability_b = 1 - probability_a

print("Player A winning probability:", round(probability_a, 3))
print("Player B winning probability:", round(probability_b, 3))
