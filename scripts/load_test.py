import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

URL = "http://127.0.0.1:8005/matchmaking/select"

WORKERS = 5
DURATION_SECONDS = 15

payload = {
    "player": {
        "player_id": "player_001",
        "elo_rating": 1500,
        "games_played": 100,
        "win_rate": 0.55,
        "recent_win_rate": 0.60,
        "avg_score": 1200,
        "quit_rate": 0.02
    },
    "candidates": [
        {
            "player_id": "player_002",
            "elo_rating": 1480,
            "games_played": 90,
            "win_rate": 0.53,
            "recent_win_rate": 0.56,
            "avg_score": 1150,
            "quit_rate": 0.03
        },
        {
            "player_id": "player_003",
            "elo_rating": 1550,
            "games_played": 120,
            "win_rate": 0.58,
            "recent_win_rate": 0.61,
            "avg_score": 1250,
            "quit_rate": 0.01
        }
    ]
}

body = json.dumps(payload).encode("utf-8")

lock = Lock()
success = 0
failed = 0

end_time = time.monotonic() + DURATION_SECONDS


def send_requests():
    global success, failed

    while time.monotonic() < end_time:
        request = urllib.request.Request(
            URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read()
                with lock:
                    success += 1

        except Exception as error:
            with lock:
                failed += 1


print(f"Starting load test: {WORKERS} workers for {DURATION_SECONDS}s")

with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    futures = [
        executor.submit(send_requests)
        for _ in range(WORKERS)
    ]

    for future in futures:
        future.result()

print("\nLoad test completed")
print(f"Successful requests: {success}")
print(f"Failed requests: {failed}")
print(f"Total requests: {success + failed}")
