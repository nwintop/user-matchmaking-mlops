"""Promote or roll back the green canary based on its Prometheus metrics.

python scripts/canary_gate.py          # report only
python scripts/canary_gate.py --apply  # promote or roll back
"""
import argparse
import json
import subprocess
import sys
from urllib.parse import quote

MIN_REQUESTS = 50
MAX_ERROR_RATE = 0.01
MAX_P95_SECONDS = 0.5
WINDOW = "5m"

JOB = 'job="matchmaking-green"'
QUERIES = {
    "requests": f"sum(increase(matchmaking_requests_total{{{JOB}}}[{WINDOW}]))",
    "errors": f"sum(increase(matchmaking_errors_total{{{JOB}}}[{WINDOW}]))",
    "p95": (
        "histogram_quantile(0.95, sum by (le) (rate("
        f"matchmaking_request_duration_seconds_bucket{{{JOB}}}[{WINDOW}])))"
    ),
}


def decide(requests, errors, p95):
    """Return (decision, reason): PROMOTE, ROLLBACK or WAIT."""
    if requests is None or requests < MIN_REQUESTS:
        return "WAIT", f"need {MIN_REQUESTS} requests, have {requests or 0:.0f}"
    if errors is None or p95 is None or p95 != p95:
        return "WAIT", "metrics are incomplete"

    error_rate = errors / requests
    if error_rate > MAX_ERROR_RATE:
        return "ROLLBACK", f"error rate {error_rate:.2%}"
    if p95 > MAX_P95_SECONDS:
        return "ROLLBACK", f"p95 latency {p95:.3f}s"
    return "PROMOTE", f"error rate {error_rate:.2%}, p95 {p95:.3f}s"


def kubectl(*args):
    return subprocess.run(
        ["kubectl", *args], check=True, capture_output=True, text=True
    ).stdout


def query(expression):
    path = (
        "/api/v1/namespaces/default/services/prometheus:9090/proxy"
        f"/api/v1/query?query={quote(expression)}"
    )
    result = json.loads(kubectl("get", "--raw", path))["data"]["result"]
    return float(result[0]["value"][1]) if result else None


def set_weights(blue, green):
    patch = [
        {"op": "replace", "path": "/spec/rules/0/backendRefs/0/weight", "value": blue},
        {"op": "replace", "path": "/spec/rules/0/backendRefs/1/weight", "value": green},
    ]
    kubectl("patch", "httproute", "matchmaking-canary",
            "--type=json", "-p", json.dumps(patch))


def promote():
    image = kubectl(
        "get", "deployment", "matchmaking-green", "-o",
        "jsonpath={.spec.template.spec.containers[0].image}",
    )
    kubectl("set", "image", "deployment/matchmaking-api",
            f"matchmaking-api={image}")
    try:
        kubectl("rollout", "status", "deployment/matchmaking-api",
                "--timeout=180s")
    except subprocess.CalledProcessError:
        kubectl("rollout", "undo", "deployment/matchmaking-api")
        set_weights(100, 0)
        raise
    print(f"Blue now runs {image}. Update k8s/deployment.yaml to match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    values = {name: query(expression) for name, expression in QUERIES.items()}
    # No error series in the window means no errors were recorded
    if values["errors"] is None and values["requests"] is not None:
        values["errors"] = 0.0

    decision, reason = decide(**values)
    print(f"{decision}: {reason}")

    if args.apply and decision == "PROMOTE":
        promote()
    elif args.apply and decision == "ROLLBACK":
        set_weights(100, 0)
        print("Canary traffic set to 0%.")

    return {"PROMOTE": 0, "ROLLBACK": 1, "WAIT": 2}[decision]


if __name__ == "__main__":
    sys.exit(main())
