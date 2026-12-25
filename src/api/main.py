
from fastapi import FastAPI, HTTPException
from pydantic import Field,BaseModel
from src.matchmaking.ranking_engine import MatchmakingEngine
import logging
from src.monitoring.prediction_logger import PredictionLogger
from fastapi import Query
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from src.monitoring.metrics import (
    MATCHMAKING_REQUESTS,
    MATCHMAKING_PREDICTIONS,
    MATCHMAKING_REQUEST_DURATION,
    MATCHMAKING_FAIRNESS_SCORE

)

import mlflow
import mlflow.sklearn

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s")

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Player Matchmaking API",
    description="ML-powered player matchmaking service",
    version="1.0.0"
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



@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "player-matchmaking-api"
    }




# Load the model once when the application starts
engine = MatchmakingEngine()
prediction_logger = PredictionLogger()


@app.post("/matchmaking/select")
def select_match(request: MatchmakingRequest):

    # 1. Count incoming matchmaking requests
    MATCHMAKING_REQUESTS.inc()

    player = request.player.model_dump()

    candidates = [
        candidate.model_dump()
        for candidate in request.candidates
    ]

    try:
        # 2. Measure model inference duration
        with MATCHMAKING_REQUEST_DURATION.time():
            result = engine.select_opponent(player, candidates)

        # 3. Count successful predictions
        MATCHMAKING_PREDICTIONS.inc()

        # 4. Track the latest fairness score
        MATCHMAKING_FAIRNESS_SCORE.set(
            result["fairness_score"]
        )

        # 5. Save prediction to SQLite
        prediction_logger.log_prediction(
            player_id=player["player_id"],
            selected_opponent=result["player_id"],
            win_probability=result["win_probability"],
            fairness_score=result["fairness_score"]
        )

        # 6. Write prediction to application logs
        logger.info(
            "Matchmaking prediction completed | "
            "player_id=%s | selected_opponent=%s | "
            "win_probability=%.4f | fairness_score=%.4f",
            player["player_id"],
            result["player_id"],
            result["win_probability"],
            result["fairness_score"]
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc

    return {
        "player_id": player["player_id"],
        "selected_opponent": result["player_id"],
        "win_probability": result["win_probability"],
        "fairness_score": result["fairness_score"]
    }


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

    metrics = prediction_logger.get_monitoring_metrics()

    return metrics

@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():

    return Response(
        content=generate_latest(),
        headers={"Content-Type": CONTENT_TYPE_LATEST}
    )

