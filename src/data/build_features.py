
import pandas as pd

# Load datasets
players = pd.read_csv("data/raw/players.csv")
matches = pd.read_csv("data/raw/matches.csv")

# Get Player A features
player_a = players.add_prefix("a_")

# Get Player B features
player_b = players.add_prefix("b_")

# Join Player A information
df = matches.merge(
    player_a,
    left_on="player_a",
    right_on="a_player_id"
)

# Join Player B information
df = df.merge(
    player_b,
    left_on="player_b",
    right_on="b_player_id"
)

# Create difference features
df["elo_difference"] = df["a_elo_rating"] - df["b_elo_rating"]

df["win_rate_difference"] = df["a_win_rate"] - df["b_win_rate"]

df["recent_win_rate_difference"] = (
    df["a_recent_win_rate"] - df["b_recent_win_rate"]
)

df["experience_difference"] = (
    df["a_games_played"] - df["b_games_played"]
)

df["score_difference"] = df["a_avg_score"] - df["b_avg_score"]

df["quit_rate_difference"] = df["a_quit_rate"] - df["b_quit_rate"]

# Create target
df["target"] = (df["winner"] == "A").astype(int)

# Select model features
feature_columns = [
    "elo_difference",
    "win_rate_difference",
    "recent_win_rate_difference",
    "experience_difference",
    "score_difference",
    "quit_rate_difference"
]

X = df[feature_columns]
y = df["target"]

# Save training dataset
training_data = X.copy()
training_data["target"] = y

training_data.to_csv("data/processed/training_data.csv", index=False)

print("Feature engineering completed!")
print("Training data shape:", training_data.shape)
print("\nFirst 5 rows:")
print(training_data.head())

print("\nTarget distribution:")
print(y.value_counts(normalize=True))
