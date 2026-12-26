import pandas as pd
import joblib
from pathlib import Path
from  sklearn.model_selection import train_test_split,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,recall_score,f1_score,roc_auc_score
)
import mlflow
import mlflow.sklearn

from src.mlops_config import MLFLOW_TRACKING_URI

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("matchmaking-model")

df = pd.read_csv('data/processed/training_data.csv')



X = df.drop(columns=["target"])
y =df["target"]

X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
max_iter = 2000
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regression", LogisticRegression(max_iter=max_iter))
])

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("algorithm", "LogisticRegression")
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    model.fit(X_train,y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }
    mlflow.log_metrics(metrics)

    thresholds = {
    "accuracy": 0.70,
    "precision": 0.70,
    "recall": 0.70,
    "f1_score": 0.70,
    "roc_auc": 0.75
    }

    failed_checks = [
    metric
    for metric, threshold in thresholds.items()
        if metrics[metric] < threshold
    ]

    if failed_checks:
        raise ValueError(
        f"Model rejected. Failed quality checks: {failed_checks}"
    )

    print("Model passed all quality checks!")

    model_info = mlflow.sklearn.log_model(
    sk_model=model,
    name="matchmaking-model"
    )

    print("\nModel evaluation:")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/matchmaking_model.pkl")
    print("\nModel saved successfully!")
    print("MLflow Run ID:", mlflow.active_run().info.run_id)

# Register the trained model
registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name="MatchmakingModel"
)

print(
    f"Registered model: {registered_model.name}, "
    f"Version: {registered_model.version}"
)