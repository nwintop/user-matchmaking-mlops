
from fastapi import FastAPI, HTTPException
from pydantic import Field,BaseModel
from src.matchmaking.ranking_engine import MatchmakingEngine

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


@app.post("/matchmaking/select")
def select_match(request: MatchmakingRequest):

    player = request.player.model_dump()

    candidates = [
        candidate.model_dump()
        for candidate in request.candidates
    ]

    try:
        result = engine.select_opponent(player, candidates)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "player_id": player["player_id"],
        "selected_opponent": result["player_id"],
        "win_probability": result["win_probability"],
        "fairness_score": result["fairness_score"]
    }
