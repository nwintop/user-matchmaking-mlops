
from mlflow import MlflowClient

client = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

MODEL_NAME = "MatchmakingModel"

# Get current champion
champion = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)

champion_run = client.get_run(champion.run_id)
champion_metrics = champion_run.data.metrics

# Get latest registered version as challenger
versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

challenger = max(
    versions,
    key=lambda version: int(version.version)
)

challenger_run = client.get_run(challenger.run_id)
challenger_metrics = challenger_run.data.metrics

# Avoid comparing a model against itself
if challenger.version == champion.version:
    print("No new challenger available.")
    raise SystemExit(0)

print("Champion version:", champion.version)
print("Challenger version:", challenger.version)

champion_f1 = champion_metrics["f1"]
challenger_f1 = challenger_metrics["f1"]
challenger_roc_auc = challenger_metrics["roc_auc"]

print("Champion F1:", champion_f1)
print("Challenger F1:", challenger_f1)
print("Challenger ROC-AUC:", challenger_roc_auc)

# Promotion decision
if challenger_roc_auc >= 0.75 and challenger_f1 >= champion_f1:

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=challenger.version
    )

    print("CHALLENGER PROMOTED TO CHAMPION")

else:
    print("CHALLENGER REJECTED")
    print("Existing champion retained.")
