REQUIRED_METRICS = {
    "accuracy": 0.70,
    "precision": 0.70,
    "recall": 0.70,
    "f1_score": 0.70,
    "roc_auc": 0.75,
}


def validate_challenger(challenger_metrics, champion_metrics):

    for metric, threshold in REQUIRED_METRICS.items():

        if metric not in challenger_metrics:
            raise ValueError(
                f"Challenger metric missing: {metric}"
            )

        if metric not in champion_metrics:
            raise ValueError(
                f"Champion metric missing: {metric}"
            )

        if challenger_metrics[metric] < threshold:
            raise ValueError(
                f"Challenger {metric} below threshold: "
                f"{challenger_metrics[metric]} < {threshold}"
            )

    if challenger_metrics["f1_score"] <= champion_metrics["f1_score"]:
        raise ValueError(
            "Challenger F1 must be strictly better than champion."
        )

    if challenger_metrics["roc_auc"] < champion_metrics["roc_auc"]:
        raise ValueError(
            "Challenger ROC-AUC cannot be worse than champion."
        )

    return True
