
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_check():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_matchmaking_success():

    payload = {
        "player": {
            "player_id": "P1000",
            "elo_rating": 1500,
            "games_played": 200,
            "win_rate": 0.65,
            "recent_win_rate": 0.70,
            "avg_score": 120,
            "quit_rate": 0.02
        },
        "candidates": [
            {
                "player_id": "P1001",
                "elo_rating": 1800,
                "games_played": 300,
                "win_rate": 0.85,
                "recent_win_rate": 0.88,
                "avg_score": 150,
                "quit_rate": 0.01
            },
            {
                "player_id": "P1002",
                "elo_rating": 1510,
                "games_played": 190,
                "win_rate": 0.66,
                "recent_win_rate": 0.69,
                "avg_score": 121,
                "quit_rate": 0.02
            }
        ]
    }

    response = client.post("/matchmaking/select", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["player_id"] == "P1000"
    assert result["selected_opponent"] in ["P1001", "P1002"]
    assert 0 <= result["win_probability"] <= 1
    assert result["fairness_score"] >= 0

    expected_fairness = abs(result["win_probability"] - 0.5)

    assert abs(result["fairness_score"] - expected_fairness) < 1e-9


def test_invalid_win_rate():

    payload = {
        "player": {
            "player_id": "P1000",
            "elo_rating": 1500,
            "games_played": 200,
            "win_rate": 1.5,
            "recent_win_rate": 0.70,
            "avg_score": 120,
            "quit_rate": 0.02
        },
        "candidates": []
    }

    response = client.post(
        "/matchmaking/select",
        json=payload
    )

    assert response.status_code == 422


def test_empty_candidates():

    payload = {
        "player": {
            "player_id": "P1000",
            "elo_rating": 1500,
            "games_played": 200,
            "win_rate": 0.65,
            "recent_win_rate": 0.70,
            "avg_score": 120,
            "quit_rate": 0.02
        },
        "candidates": []
    }

    response = client.post(
        "/matchmaking/select",
        json=payload
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "No candidates available"
