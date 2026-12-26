
from mlflow import MlflowClient
from src.mlops_config import MLFLOW_TRACKING_URI, MODEL_NAME

client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

current = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)

previous = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="previous_champion"
)

if current.version == previous.version:
    raise ValueError(
        "Current and previous champion are the same version."
    )

if previous.status != "READY":
    raise ValueError(
        f"Previous champion is not READY: {previous.status}"
    )

print("Current champion:", current.version)
print("Previous champion:", previous.version)

# Save current champion as the next rollback target.
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="previous_champion",
    version=current.version
)

# Restore previous champion.
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=previous.version
)

updated = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)

print("\nROLLBACK COMPLETED")
print("Restored champion:", updated.version)
