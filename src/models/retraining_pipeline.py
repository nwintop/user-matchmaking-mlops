import logging
import subprocess
import sys
import os

from mlflow import MlflowClient

from src.mlops_config import MLFLOW_TRACKING_URI, MODEL_NAME
from src.monitoring.prometheus_drift import refresh_drift_metrics
from src.monitoring.retraining_decision import (
    evaluate_retraining_decision,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(command, env=None):
    logger.info("Executing: %s", " ".join(command))
    subprocess.run(command, check=True, env=env)


def get_registered_versions(client):
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )
    return {version.version for version in versions}


def run_retraining_pipeline():

    drift_results = refresh_drift_metrics()

    decision = evaluate_retraining_decision(drift_results)

    logger.info("Retraining decision: %s", decision)

    if decision != "RETRAINING_EVALUATION_REQUIRED":
        logger.info("Challenger training skipped.")
        return decision

    client = MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    # Snapshot versions before training.
    versions_before = get_registered_versions(client)

    # Train challenger.
    run_command([
        sys.executable,
        "-m",
        "src.models.train_challenger",
    ])

    # Identify versions created by this training run.
    versions_after = get_registered_versions(client)

    new_versions = versions_after - versions_before

    if len(new_versions) != 1:
        raise RuntimeError(
            "Expected exactly one newly registered model version. "
            f"Found: {sorted(new_versions)}. Promotion cancelled."
        )

    challenger_version = new_versions.pop()

    challenger = client.get_model_version(
        name=MODEL_NAME,
        version=challenger_version,
    )

    if challenger.status != "READY":
        raise RuntimeError(
            f"Challenger {challenger_version} is not READY."
        )

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="champion",
    )

    if challenger.version == champion.version:
        raise RuntimeError(
            "Challenger and champion are the same version."
        )

    logger.info(
        "New challenger identified: version %s",
        challenger.version,
    )

    env = os.environ.copy()
    env["CHALLENGER_VERSION"] = challenger.version

    run_command([
        sys.executable,
        "-m",
        "src.models.promote_model",
    ], env=env)

    logger.info(
        "Retraining pipeline completed. Promoted version: %s",
        challenger.version,
    )

    return "PROMOTION_COMPLETED"


if __name__ == "__main__":
    result = run_retraining_pipeline()
    print("\nPIPELINE RESULT:", result)
