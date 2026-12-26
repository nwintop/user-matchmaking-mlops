
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.mlops_config import MLFLOW_TRACKING_URI, MODEL_NAME

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("matchmaking-model")

# Load the same dataset used by the champion.
df = pd.read_csv("data/processed/training_data.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Different algorithm: Random Forest.
model = Pipeline([
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

with mlflow.start_run() as run:

    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 42,
        "test_size": 0.2
    })

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    mlflow.log_metrics(metrics)

    print("\nRandom Forest evaluation:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    thresholds = {
        "accuracy": 0.70,
        "precision": 0.70,
        "recall": 0.70,
        "f1_score": 0.70,
        "roc_auc": 0.75
    }

    failed_checks = [
        name for name, threshold in thresholds.items()
        if metrics[name] < threshold
    ]

    if failed_checks:
        raise ValueError(
            f"Challenger failed quality checks: {failed_checks}"
        )

    model_info = mlflow.sklearn.log_model(
    sk_model=model,
    name="matchmaking-random-forest",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME
    )

    print("\nChallenger registered successfully!")
    print("Model:", registered.name)
    print("Version:", registered.version)
    print("Run ID:", run.info.run_id)
