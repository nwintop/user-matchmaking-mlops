from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

import logging

from src.matchmaking.ranking_engine import MatchmakingEngine
from src.monitoring.prediction_logger import PredictionLogger

from src.monitoring.metrics import (
    MATCHMAKING_ERRORS,
    MATCHMAKING_REQUESTS,
    MATCHMAKING_PREDICTIONS,
    MATCHMAKING_REQUEST_DURATION,
    MATCHMAKING_FAIRNESS_SCORE,
    MATCHMAKING_MODEL_INFO,
)
from src.monitoring.prometheus_drift import publish_drift_metrics
from src.monitoring.prometheus_performance import (
    refresh_model_performance_metrics
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Player Matchmaking API",
    description="ML-powered player matchmaking service",
    version="1.0.0",
)


class Player(BaseModel):
    player_id: str
    elo_rating: float
    games_played: int = Field(ge=0)
    win_rate: float = Field(ge=0, le=1)
    recent_win_rate: float = Field(ge=0, le=1)
    avg_score: float
    quit_rate: float = Field(ge=0, le=1)


class MatchmakingRequest(BaseModel):
    player: Player
    candidates: list[Player]


# Initialize model and prediction logger
engine = MatchmakingEngine()
prediction_logger = PredictionLogger()

MATCHMAKING_MODEL_INFO.labels(
    model_name=engine.model_name,
    model_version=engine.model_version
).set(1)


@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "player-matchmaking-api",
        "model_name": engine.model_name,
        "model_version": engine.model_version
    }


@app.post("/matchmaking/select")
def select_match(request: MatchmakingRequest):

    MATCHMAKING_REQUESTS.inc()

    player = request.player.model_dump()

    candidates = [
        candidate.model_dump()
        for candidate in request.candidates
    ]

    try:
        if not candidates:
            raise ValueError("No candidates available")

        # Run matchmaking inference
        with MATCHMAKING_REQUEST_DURATION.time():
            result = engine.select_opponent(player, candidates)

        # Find the selected candidate
        selected_candidate = next(
            candidate
            for candidate in candidates
            if candidate["player_id"] == result["player_id"]
        )

        # Store model input features
        feature_row = engine.build_features(
            player,
            selected_candidate
        ).to_dict(orient="records")[0]

        features = {
            key: float(value)
            for key, value in feature_row.items()
        }

        # Save prediction with model version and features
        prediction_logger.log_prediction(
            player_id=player["player_id"],
            selected_opponent=result["player_id"],
            win_probability=result["win_probability"],
            fairness_score=result["fairness_score"],
            features=features,
            model_version=engine.model_version
        )

        MATCHMAKING_PREDICTIONS.inc()

        MATCHMAKING_FAIRNESS_SCORE.set(
            result["fairness_score"]
        )

        logger.info(
            "Matchmaking prediction completed | "
            "player_id=%s | selected_opponent=%s | "
            "win_probability=%.4f | fairness_score=%.4f | "
            "model_version=%s",
            player["player_id"],
            result["player_id"],
            result["win_probability"],
            result["fairness_score"],
            engine.model_version
        )

        return {
            "player_id": player["player_id"],
            "selected_opponent": result["player_id"],
            "win_probability": result["win_probability"],
            "fairness_score": result["fairness_score"],
            "model_version": engine.model_version
        }

    except ValueError as exc:
        logger.warning("Invalid matchmaking request: %s", exc)

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        MATCHMAKING_ERRORS.inc()
        logger.exception("Unexpected matchmaking error")

        raise HTTPException(
            status_code=500,
            detail="Internal matchmaking error"
        ) from exc


@app.get("/monitoring/predictions")
def get_prediction_history(
    limit: int = Query(default=100, ge=1, le=1000)
):
    predictions = prediction_logger.get_predictions(
        limit=limit
    )

    return {
        "total": len(predictions),
        "predictions": predictions
    }


@app.get("/monitoring/metrics")
def get_monitoring_metrics():
    return prediction_logger.get_monitoring_metrics()


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():

    try:
        refresh_model_performance_metrics()

        latest = prediction_logger.latest_drift_run()
        if latest:
            publish_drift_metrics(*latest)
    except Exception:
        logger.exception("Failed to refresh monitoring metrics")

    return Response(
        content=generate_latest(),
        headers={"Content-Type": CONTENT_TYPE_LATEST}
    )