
from mlflow import MlflowClient

client = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

MODEL_NAME = "MatchmakingModel"

# Show current champion
current = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)

print("Current champion:", current.version)

# Set the previous stable version as champion
ROLLBACK_VERSION = "1"

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=ROLLBACK_VERSION
)

# Verify rollback
updated = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)

print("Rollback completed!")
print("New champion:", updated.version)
