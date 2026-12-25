
import numpy as np
import pandas as pd

# Load player data
players = pd.read_csv("data/raw/players.csv")

np.random.seed(42)

NUM_MATCHES = 5000

matches = []

for i in range(NUM_MATCHES):

    # Randomly select two different players
    player_a, player_b = np.random.choice(
        players.index,
        size=2,
        replace=False
    )

    a = players.iloc[player_a]
    b = players.iloc[player_b]

    # Calculate probability of Player A winning
    probability_a = 1 / (
        1 + 10 ** ((b["true_skill"] - a["true_skill"]) / 400)
    )

    # Simulate match outcome
    winner = np.random.choice(
        ["A", "B"],
        p=[probability_a, 1 - probability_a]
    )

    matches.append({
        "player_a": a["player_id"],
        "player_b": b["player_id"],
        "elo_a": a["elo_rating"],
        "elo_b": b["elo_rating"],
        "elo_difference": a["elo_rating"] - b["elo_rating"],
        "winner": winner
    })

# Convert records into DataFrame
matches_df = pd.DataFrame(matches)

# Save match dataset
matches_df.to_csv("data/raw/matches.csv", index=False)

print("Match dataset generated successfully!")
print("Shape:", matches_df.shape)
print(matches_df.head())

print("\nWinner distribution:")
print(matches_df["winner"].value_counts(normalize=True))
