
import os
import logging

from mlflow import MlflowClient

from src.mlops_config import MLFLOW_TRACKING_URI, MODEL_NAME
from src.models.promotion_policy import validate_challenger

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def promote_model():

    challenger_version = os.getenv("CHALLENGER_VERSION")

    if not challenger_version:
        raise ValueError(
            "Set CHALLENGER_VERSION before running promotion."
        )

    client = MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="champion"
    )

    challenger = client.get_model_version(
        name=MODEL_NAME,
        version=challenger_version
    )

    if challenger.version == champion.version:
        raise ValueError("Challenger is already champion.")

    if challenger.status != "READY":
        raise ValueError(
            f"Challenger is not READY: {challenger.status}"
        )

    challenger_run = client.get_run(challenger.run_id)
    champion_run = client.get_run(champion.run_id)

    if challenger_run.info.status != "FINISHED":
        raise ValueError("Challenger training did not finish.")

    champion_metrics = champion_run.data.metrics
    challenger_metrics = challenger_run.data.metrics

    # Apply tested promotion quality gates.
    validate_challenger(
        challenger_metrics,
        champion_metrics
    )

    logger.info("Challenger passed quality gates.")

    logger.info("Champion: %s", champion.version)
    logger.info("Challenger: %s", challenger.version)

    # Preserve previous champion.
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="previous_champion",
        version=champion.version
    )

    # Promote challenger.
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=challenger.version
    )

    # Verify promotion.
    updated = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="champion"
    )

    if updated.version != challenger.version:
        raise RuntimeError("Champion promotion verification failed.")

    logger.info(
        "Promotion successful. Previous=%s New=%s",
        champion.version,
        updated.version
    )


if __name__ == "__main__":
    promote_model()
