"""One drift evaluation run. Scheduled by k8s/drift-cronjob.yaml."""
from src.monitoring.prediction_logger import PredictionLogger
from src.monitoring.prometheus_drift import compute_drift
from src.monitoring.retraining_decision import evaluate_retraining_decision


def main():
    store = PredictionLogger()
    results = compute_drift()
    decision = evaluate_retraining_decision(results)
    store.save_drift_run(results, decision)
    print(f"Retraining decision: {decision}")


if __name__ == "__main__":
    main()
