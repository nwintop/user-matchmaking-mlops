
from prometheus_client import Counter, Histogram, Gauge


# API metrics
MATCHMAKING_REQUESTS = Counter(
    "matchmaking_requests_total",
    "Total number of matchmaking requests"
)

MATCHMAKING_PREDICTIONS = Counter(
    "matchmaking_predictions_total",
    "Total number of successful matchmaking predictions"
)

MATCHMAKING_REQUEST_DURATION = Histogram(
    "matchmaking_request_duration_seconds",
    "Time taken to process matchmaking requests"
)

MATCHMAKING_FAIRNESS_SCORE = Gauge(
    "matchmaking_fairness_score",
    "Fairness score of the latest selected matchup"
)

MATCHMAKING_MODEL_INFO = Gauge(
    "matchmaking_model_info",
    "Currently loaded matchmaking model version",
    ["model_name", "model_version"]
)

MATCHMAKING_ERRORS = Counter(
    "matchmaking_errors_total",
    "Total number of matchmaking endpoint errors"
)


# Model quality metrics
MATCHMAKING_MODEL_ACCURACY = Gauge(
    "matchmaking_model_accuracy",
    "Model accuracy by model version",
    ["model_version"]
)

MATCHMAKING_MODEL_PRECISION = Gauge(
    "matchmaking_model_precision",
    "Model precision by model version",
    ["model_version"]
)

MATCHMAKING_MODEL_RECALL = Gauge(
    "matchmaking_model_recall",
    "Model recall by model version",
    ["model_version"]
)

MATCHMAKING_MODEL_F1 = Gauge(
    "matchmaking_model_f1",
    "Model F1 score by model version",
    ["model_version"]
)

MATCHMAKING_MODEL_ROC_AUC = Gauge(
    "matchmaking_model_roc_auc",
    "Model ROC-AUC by model version",
    ["model_version"]
)

MATCHMAKING_MODEL_LABELLED_SAMPLES = Gauge(
    "matchmaking_model_labelled_samples",
    "Number of labelled predictions by model version",
    ["model_version"]
)
MATCHMAKING_FEATURE_PSI = Gauge(
    "matchmaking_feature_psi",
    "Population Stability Index by feature",
    ["feature"]
)

MATCHMAKING_FEATURE_DRIFT_STATUS = Gauge(
    "matchmaking_feature_drift_status",
    "Drift status: 0=stable, 1=warning, 2=critical, 3=insufficient data",
    ["feature"]
)

MATCHMAKING_DRIFT_SAMPLE_COUNT = Gauge(
    "matchmaking_drift_sample_count",
    "Production feature observations available for drift monitoring",
    ["feature"]
)
MATCHMAKING_RETRAINING_DECISION = Gauge(
    "matchmaking_retraining_decision",
    "Retraining decision: 0=no action, 1=monitor, "
    "2=retraining evaluation required, 3=insufficient data"
)