
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from src.monitoring.drift_detector import calculate_psi


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TRAINING_DATA = "data/processed/training_data.csv"
PRODUCTION_DB = "data/predictions.db"
HISTORY_FILE = Path("data/drift_history.csv")

FEATURE_COLUMNS = [
    "elo_difference",
    "win_rate_difference",
    "recent_win_rate_difference",
    "experience_difference",
    "score_difference",
    "quit_rate_difference"
]

run_timestamp = datetime.now(timezone.utc).isoformat()


# --------------------------------------------------
# 2. Load training reference data
# --------------------------------------------------

training_df = pd.read_csv(TRAINING_DATA)


# --------------------------------------------------
# 3. Load production prediction data
# --------------------------------------------------

conn = sqlite3.connect(PRODUCTION_DB)

try:
    production_df = pd.read_sql_query(
        """
        SELECT features_json
        FROM predictions
        WHERE features_json IS NOT NULL
        """,
        conn
    )
finally:
    conn.close()


if production_df.empty:
    raise ValueError("No production feature data available.")


# --------------------------------------------------
# 4. Convert JSON into DataFrame
# --------------------------------------------------

production_features = pd.DataFrame(
    production_df["features_json"].apply(json.loads).tolist()
)


# --------------------------------------------------
# 5. Calculate PSI and record history
# --------------------------------------------------

print("\n========== DATA DRIFT REPORT ==========")

history_records = []

drift_detected = False
warning_detected = False
insufficient_data = False

for feature in FEATURE_COLUMNS:

    try:
        psi = calculate_psi(
            training_df[feature],
            production_features[feature]
        )

    except (ValueError, KeyError) as error:

        status = "INSUFFICIENT_DATA"
        psi = None
        insufficient_data = True

        print(f"{feature}: {status} - {error}")

    else:

        if psi < 0.10:
            status = "STABLE"

        elif psi < 0.25:
            status = "WARNING"
            warning_detected = True

        else:
            status = "CRITICAL"
            drift_detected = True

        print(f"{feature}: PSI={psi:.4f} | {status}")

    history_records.append({
        "timestamp": run_timestamp,
        "feature": feature,
        "psi": psi,
        "status": status,
        "production_sample_count": len(production_features)
    })


# --------------------------------------------------
# 6. Save monitoring history
# --------------------------------------------------

HISTORY_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

history_df = pd.DataFrame(history_records)

history_df.to_csv(
    HISTORY_FILE,
    mode="a",
    header=not HISTORY_FILE.exists(),
    index=False
)

print(f"\nMonitoring history saved: {HISTORY_FILE}")


# --------------------------------------------------
# 7. Overall monitoring decision
# --------------------------------------------------

print("\n========== MONITORING SUMMARY ==========")

if drift_detected:
    print("CRITICAL ALERT: Significant data drift detected!")

elif insufficient_data:
    print("DRIFT STATUS UNAVAILABLE: Insufficient data.")

elif warning_detected:
    print("WARNING: Moderate drift detected.")

else:
    print("ALL FEATURES STABLE.")

print("\n========================================")
