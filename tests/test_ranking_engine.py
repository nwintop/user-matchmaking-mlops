from src.matchmaking.ranking_engine import MatchmakingEngine
import pytest

def test_select_fairest_opponent():

    engine = MatchmakingEngine()

    # Mock ML predictions to isolate ranking logic
    engine.predict_win_probability = lambda player_a, candidate: {
        "P1001": 0.90,
        "P1002": 0.52,
        "P1003": 0.70
    }[candidate["player_id"]]

    player_a = {"player_id": "P1000"}

    candidates = [
        {"player_id": "P1001"},
        {"player_id": "P1002"},
        {"player_id": "P1003"}
    ]

    selected = engine.select_opponent(player_a, candidates)

    assert selected["player_id"] == "P1002"
    assert selected["fairness_score"] == pytest.approx(0.02)


def test_empty_candidates():

    engine = MatchmakingEngine()

    player_a = {"player_id": "P1000"}

    with pytest.raises(ValueError, match="No candidates available"):
        engine.select_opponent(player_a, [])