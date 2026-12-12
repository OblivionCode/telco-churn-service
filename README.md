# Telco Churn Service

> Churn model (test ROC-AUC 0.84) served as a validated, tested, containerised FastAPI service with request logging and feature-drift detection.

**Status:** Phases 0-3 done (restructure, servable model, API, Docker + CI) plus the drift module.
**TODO:** scheduled retraining with promotion gate, Locust load test, public deployment (see Roadmap).

## Quickstart

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=src:.              # Windows PowerShell: $env:PYTHONPATH="src;."
python -m churn.train                # trains, logs to MLflow (sqlite), writes models/model.joblib
uvicorn app.main:app --reload        # docs at http://localhost:8000/docs
pytest -q
python scripts/simulate_drift.py     # drift demo
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs + model registry
```

Docker (trains the model during the build, so the image is self-contained):

```bash
docker build -t churn-api . && docker run -p 8000:8000 churn-api
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @example.json
```

## Endpoints

| Route | Purpose |
|---|---|
| `GET /health` | status, model version, decision threshold |
| `POST /predict` | one customer -> probability, label, threshold, model version |
| `POST /predict/batch` | up to 1000 customers |
| `GET /drift` | PSI/KS of logged live requests vs. training reference |

## Design decisions

- **One artifact = preprocessing + model + threshold + version.** The sklearn `Pipeline` is saved whole, so train/serve skew is impossible by construction.
- **Threshold chosen on a validation split**, test set touched once (60/20/20 stratified).
- **Data contract in two places, kept in sync by a test:** Pandera validates training data, Pydantic validates requests.
- **Unseen categories and blank `TotalCharges`** are handled in the pipeline and covered by tests.
- **Serving does not depend on MLflow.** MLflow is for tracking and the registry; the API loads a `joblib` artifact.

## Results

| Metric (held-out test) | Value |
|---|---|
| ROC-AUC | 0.842 |
| PR-AUC | 0.653 |
| F1 @ threshold 0.33 | 0.636 |
| Precision / Recall | 0.553 / 0.749 |

Drift demo (`scripts/simulate_drift.py`): resampled normal traffic -> no feature flagged. Shifted traffic (shorter tenure, +$20 charges, more month-to-month) -> `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract` flagged (PSI > 0.2).

## What broke and how I fixed it

- Pandera rejected my "cleaned" data because pandas 3 uses a `str` dtype, not `object`, so my `dtype == object` check silently skipped the Yes/No -> 1/0 mapping. Schema validation caught it before any model trained; the fix was a dtype-agnostic check.
- MLflow 3 refused to log `HistGradientBoostingClassifier` with its default safe serializer. I switched to `cloudpickle` for the registry copy.

## Roadmap

- [ ] `scripts/retrain.py`: retrain, compare to current model on a fixed holdout, promote only if not worse; trigger via scheduled GitHub Action
- [ ] Locust load test, with p50/p95 latency and RPS in this README
- [ ] Deploy (Render / Fly.io / HF Docker Space) and add the live URL here
- [ ] Architecture diagram
