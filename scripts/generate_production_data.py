
import random
import requests

API_URL = "http://localhost:8000/matchmaking/select"

for i in range(200):

    # Simulate players with higher Elo ratings
    player = {
        "player_id": f"PLAYER_{i}",
        "elo_rating": random.randint(1900, 2400),
        "win_rate": random.uniform(0.65, 0.90),
        "recent_win_rate": random.uniform(0.65, 0.90),
        "games_played": random.randint(1000, 3000),
        "avg_score": random.randint(800, 1200),
        "quit_rate": random.uniform(0.01, 0.08)
    }

    candidates = [
        {
            "player_id": f"CANDIDATE_{i}_1",
            "elo_rating": random.randint(1800, 2300),
            "win_rate": random.uniform(0.60, 0.85),
            "recent_win_rate": random.uniform(0.60, 0.85),
            "games_played": random.randint(800, 2500),
            "avg_score": random.randint(750, 1150),
            "quit_rate": random.uniform(0.01, 0.08)
        },
        {
            "player_id": f"CANDIDATE_{i}_2",
            "elo_rating": random.randint(1800, 2300),
            "win_rate": random.uniform(0.60, 0.85),
            "recent_win_rate": random.uniform(0.60, 0.85),
            "games_played": random.randint(800, 2500),
            "avg_score": random.randint(750, 1150),
            "quit_rate": random.uniform(0.01, 0.08)
        }
    ]

    response = requests.post(
        API_URL,
        json={
            "player": player,
            "candidates": candidates
        },
        timeout=10
    )

    if response.status_code != 200:
        print(f"Request {i + 1} failed:", response.text)
    else:
        print(f"Request {i + 1}/200 successful")

print("Production data generation completed.")
