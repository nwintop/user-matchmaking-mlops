
import pandas as pd

HISTORY_FILE = "data/drift_history.csv"

# Load historical drift records
df = pd.read_csv(HISTORY_FILE)

if df.empty:
    raise ValueError("No drift history available.")

# Remove records without PSI values
df = df.dropna(subset=["psi"])

if df.empty:
    raise ValueError("No valid PSI observations available.")

# Latest PSI for each feature
latest = (
    df.sort_values("timestamp")
    .groupby("feature")
    .tail(1)
)

print("\n========== LATEST DRIFT REPORT ==========")

for _, row in latest.iterrows():
    print(
        f"{row['feature']}: "
        f"PSI={row['psi']:.4f} | {row['status']}"
    )

# Average PSI by feature
average = (
    df.groupby("feature")["psi"]
    .mean()
    .sort_values(ascending=False)
)

print("\n========== AVERAGE PSI BY FEATURE ==========")

print(average.to_string())

# Highest drift feature
highest_feature = average.index[0]
highest_psi = average.iloc[0]

print("\n========== DRIFT ANALYSIS ==========")

print("Highest drift feature:", highest_feature)
print("Average PSI:", round(highest_psi, 4))
