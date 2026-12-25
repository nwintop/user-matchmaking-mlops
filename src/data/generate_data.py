
import numpy as np
import pandas as pd

np.random.seed(42)

NUM_PLAYERS = 1000

# Hidden ground-truth skill, used only for simulation
true_skill = np.random.normal(1500, 250, NUM_PLAYERS)

df = pd.DataFrame({
    "player_id": [f"P{i:04d}" for i in range(1, NUM_PLAYERS + 1)],

    # Observable features correlated with hidden skill
    "elo_rating": (
        true_skill + np.random.normal(0, 100, NUM_PLAYERS)
    ).clip(800, 2500).astype(int),

    "games_played": np.random.randint(10, 3000, NUM_PLAYERS),

    "win_rate": (
        0.50 + (true_skill - 1500) / 2000
        + np.random.normal(0, 0.06, NUM_PLAYERS)
    ).clip(0.30, 0.80).round(3),

    "recent_win_rate": (
        0.50 + (true_skill - 1500) / 1800
        + np.random.normal(0, 0.10, NUM_PLAYERS)
    ).clip(0.25, 0.90).round(3),

    "avg_score": (
        750 + (true_skill - 1500) * 0.25
        + np.random.normal(0, 70, NUM_PLAYERS)
    ).clip(100, 1500).round(2),

    "quit_rate": np.random.uniform(0, 0.30, NUM_PLAYERS).round(3),

    "avg_latency": np.random.randint(20, 200, NUM_PLAYERS),

    "region": np.random.choice(["IN", "US", "UK"], NUM_PLAYERS),

    "game_mode": np.random.choice(["CLASSIC", "RAPID"], NUM_PLAYERS),

    # Never use this as an ML input
    "true_skill": true_skill
})

df.to_csv("data/raw/players.csv", index=False)

print("Player dataset regenerated!")
print(df.head())
