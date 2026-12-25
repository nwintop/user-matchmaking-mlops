
from prometheus_client import Counter, Histogram, Gauge


# Total incoming matchmaking requests
MATCHMAKING_REQUESTS = Counter(
    "matchmaking_requests_total",
    "Total number of matchmaking requests"
)


# Total successful predictions
MATCHMAKING_PREDICTIONS = Counter(
    "matchmaking_predictions_total",
    "Total number of successful matchmaking predictions"
)


# API request processing time
MATCHMAKING_REQUEST_DURATION = Histogram(
    "matchmaking_request_duration_seconds",
    "Time taken to process matchmaking requests"
)


# Fairness score of selected matchups
MATCHMAKING_FAIRNESS_SCORE = Gauge(
    "matchmaking_fairness_score",
    "Fairness score of the latest selected matchup"
)
