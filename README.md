# Player Matchmaking MLOps

An API that picks the fairest opponent for a player, wrapped in an end-to-end MLOps setup: training, model registry, CI, container images, Kubernetes, canary releases, monitoring and drift checks.

This is a learning project. **The data is synthetic** and the Kubernetes cluster is local. See [Limitations](#limitations).

## How matching works

For each candidate, a model predicts the probability that the player beats them. The candidate whose probability is closest to 50% is selected.

The model is a logistic regression on the differences between two players: Elo rating, win rate, recent win rate, games played, average score and quit rate.

### Results

Measured on a 20% hold-out of 5,000 simulated matches:

| | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Baseline: higher Elo wins | 0.743 | 0.743 | 0.826 |
| Logistic regression | 0.756 | 0.760 | 0.838 |

The model is only slightly better than the Elo rule. The value of this project is in the delivery and operations around the model, not in the model itself.

## Architecture

```mermaid
flowchart LR
    subgraph build["Build"]
        data["Synthetic data"] --> train["Training"]
        train --> mlflow[("MLflow registry")]
        train --> pkl["Model file"]
    end

    pkl --> ci["GitHub Actions:<br/>test, build, smoke test"]
    ci --> hub[("Docker Hub")]

    subgraph k8s["Local Kubernetes cluster"]
        gw["Envoy Gateway"]
        gw -- "90%" --> blue["API (blue)"]
        gw -- "10%" --> green["API (green, canary)"]
        blue --> pg[("PostgreSQL")]
        green --> pg
        cron["Drift CronJob<br/>every 5 minutes"] <--> pg
        prom["Prometheus"] -- scrapes --> blue
        prom -- scrapes --> green
    end

    client["Client"] --> gw
    hub -. image .-> k8s
    gate["canary_gate.py<br/>(run by hand)"] -- reads --> prom
    gate -- "promotes or rolls back" --> gw
```

The API serves the model file built into its image. The MLflow registry tracks versions, but changing the champion there does not change what is deployed.

## Run it locally

There are three ways, from quickest to most complete. The commands are for macOS or Linux and were developed on an Apple Silicon Mac.

| Option | What you get |
|---|---|
| [A. Docker](#a-docker-only) | The API |
| [B. Python](#b-python-development) | API, tests and model training |
| [C. Kubernetes](#c-full-stack-on-kubernetes) | The whole architecture above |

### Prerequisites

| Tool | Used by | Tested with | Check |
|---|---|---|---|
| [Git](https://git-scm.com/downloads) | B, C | 2.55 | `git --version` |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | A, C | Docker 29.10 | `docker --version` |
| [Python](https://www.python.org/downloads/) 3.12 | B, C (canary gate) | 3.12.10 | `python3.12 --version` |
| [kubectl](https://kubernetes.io/docs/tasks/tools/) | C | 1.36 | `kubectl version --client` |
| [Helm](https://helm.sh/docs/intro/install/) | C | 4.3 | `helm version` |

For option C, give Docker Desktop at least 4 CPUs and 8 GB of memory.

Get the code (B and C):

```bash
git clone https://github.com/nwintop/user-matchmaking-mlops.git
cd user-matchmaking-mlops
```

### A. Docker only

```bash
docker run --rm -p 8000:8000 nwintop/user-matchmaking-mlops:latest
```

Open http://localhost:8000/docs.

![API documentation page listing the endpoints](docs/images/api-docs.png)

To try a match, expand `POST /matchmaking/select`, click **Try it out**, paste this body and click **Execute**:

```json
{
  "player":     {"player_id": "1", "elo_rating": 1200, "games_played": 100, "win_rate": 0.55, "recent_win_rate": 0.60, "avg_score": 750, "quit_rate": 0.02},
  "candidates": [{"player_id": "2", "elo_rating": 1210, "games_played": 90,  "win_rate": 0.54, "recent_win_rate": 0.58, "avg_score": 730, "quit_rate": 0.03}]
}
```

You should get a `200` response like this:

![Successful match response showing the selected opponent and win probability](docs/images/api-response.png)

| Endpoint | Purpose |
|---|---|
| `GET /` | Health check and model version |
| `POST /matchmaking/select` | Choose an opponent |
| `GET /monitoring/predictions` | Recent predictions |
| `GET /monitoring/metrics` | Summary statistics |
| `GET /metrics` | Prometheus metrics |

Press `Ctrl+C` to stop.

### B. Python development

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

PREDICTION_DB_PATH=/tmp/test.db python -m pytest   # run the tests
uvicorn src.api.main:app --reload                  # start the API on port 8000
```

Without `DB_HOST` set, predictions are stored in SQLite.

**Train a model.** Start MLflow in one terminal and leave it running:

```bash
source .venv/bin/activate
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5050
```

In a second terminal:

```bash
source .venv/bin/activate
python -m src.data.generate_data
python -m src.data.generate_matches
python -m src.data.build_features
python -m src.models.train              # overwrites models/matchmaking_model.pkl
python -m src.models.train_challenger   # random forest challenger
```

Runs and model versions appear at http://localhost:5050.

`promote_model` moves the `champion` alias to a challenger only if it passes the quality thresholds, has a better F1 and has no worse ROC-AUC. `rollback_model` restores the previous champion. `retraining_pipeline` trains a challenger when the drift check calls for it.

### C. Full stack on Kubernetes

**1. Start a cluster.** In Docker Desktop, open **Settings → Kubernetes**, enable it and apply. Then check it:

```bash
kubectl config use-context docker-desktop
kubectl get nodes        # every node should be Ready
```

**2. Install Envoy Gateway.**

```bash
helm install eg oci://docker.io/envoyproxy/gateway-helm --version v1.10.1 \
  -n envoy-gateway-system --create-namespace
kubectl wait -n envoy-gateway-system deploy/envoy-gateway --for=condition=Available --timeout=180s

kubectl apply -f - <<EOF
apiVersion: gateway.networking.k8s.io/v1
kind: GatewayClass
metadata:
  name: eg
spec:
  controllerName: gateway.envoyproxy.io/gatewayclass-controller
EOF
```

**3. Create the secret.** Replace both values with your own:

```bash
kubectl create secret generic matchmaking-secrets \
  --from-literal=API_TOKEN=change-me --from-literal=DB_PASSWORD=change-me
```

**4. Deploy.**

```bash
kubectl apply -f k8s/config.yaml -f k8s/postgres.yaml -f k8s/prometheus.yaml
kubectl rollout status statefulset/postgres

kubectl apply -f k8s/deployment.yaml -f k8s/green-deployment.yaml \
  -f k8s/blue-service.yaml -f k8s/green-service.yaml \
  -f k8s/gateway.yaml -f k8s/canary-route.yaml -f k8s/drift-cronjob.yaml

kubectl get pods         # wait until all are Running
kubectl get gateway      # PROGRAMMED should be True
```

**5. Open the services.** Run each command in its own terminal and leave it running:

```bash
# API through the gateway: http://localhost:8080/docs
kubectl port-forward -n envoy-gateway-system \
  "$(kubectl get svc -n envoy-gateway-system -l gateway.envoyproxy.io/owning-gateway-name=matchmaking-gateway -o name)" 8080:80
```

```bash
# Prometheus: http://localhost:9090
kubectl port-forward svc/prometheus 9090:9090
```

In Prometheus, under **Status → Target health**, both API targets should be `UP`:

![Prometheus target health with the blue and green APIs up](docs/images/prometheus-targets.png)

Send some requests, then run the query `matchmaking_predictions_total` on the **Graph** tab:

![Prometheus graph of total predictions per pod](docs/images/prometheus-graph.png)

`k8s/hpa.yaml` is optional and needs [metrics-server](https://github.com/kubernetes-sigs/metrics-server).

**6. Clean up** when you are done:

```bash
kubectl delete -f k8s/
kubectl delete pvc data-postgres-0      # deletes stored predictions
kubectl delete secret matchmaking-secrets
helm uninstall eg -n envoy-gateway-system
```

### Release a new version

1. Push to `main`. CI publishes an image tagged with the commit SHA.
2. Set that image in `k8s/green-deployment.yaml` and `k8s/drift-cronjob.yaml`, then apply both.
3. Send traffic through the gateway.
4. Run the gate with the virtual environment active:

   ```bash
   python scripts/canary_gate.py          # report only
   python scripts/canary_gate.py --apply  # promote or roll back
   ```

The gate waits for 50 canary requests in 5 minutes. It rolls back if more than 1% fail or p95 latency is above 0.5 s. After a promotion, update the image in `k8s/deployment.yaml`.

### Troubleshooting

| Problem | What to check |
|---|---|
| `port is already allocated` or `address already in use` | Another program is using the port. Stop it, or change the local port number. |
| Pod in `CrashLoopBackOff` | `kubectl logs <pod> --previous` |
| `matchmaking-secrets` not found | Do step 3, then `kubectl rollout restart deploy` |
| Gateway `PROGRAMMED` is `False` | `kubectl describe gateway matchmaking-gateway` |
| Services unreachable and `kube-proxy` pods restarting | Seen with Docker Desktop's `kind-cloud-provider` container. `docker stop kind-cloud-provider` fixed it. |

## Limitations

**Data and model**

- All players and matches are simulated. Scores show how well the model recovers the simulator's rules, not how it would do with real players.
- The model barely beats the Elo baseline.
- Matching ignores latency, region and game mode, and there is no queue or waiting time.
- Drift detection compares requests with the training data. With test traffic its results mean nothing.
- Match outcomes are recorded by hand, so live accuracy is rarely available.

**Security**

- The API has no authentication. Anyone who can reach it can read the prediction history.
- Traffic is plain HTTP.
- Database files and model artifacts are committed to Git.

**Operations**

- PostgreSQL and Prometheus are single instances with no backups.
- There are no alerts and no Grafana dashboards.
- The canary gate is run by hand. It checks errors and latency, not prediction quality, and its rollback has only been unit tested.
- Drift does not trigger retraining automatically, and a promoted model is not deployed automatically.
- The retraining pipeline has no automated tests.
- The Docker Compose Prometheus config scrapes APIs on host ports 8005 and 18005, not the Compose `api` service.
