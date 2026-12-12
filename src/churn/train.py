"""Train the churn pipeline, pick a threshold, log to MLflow, save one serving artifact.

    python -m churn.train                # with MLflow tracking + registry
    python -m churn.train --no-track     # no MLflow (used inside Docker)
"""
import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import CATEGORICAL, DATA_PATH, FEATURES, MODEL_DIR, NUMERIC, TARGET
from churn.data import load_clean_validated


def build_pipeline(max_iter: int = 300, learning_rate: float = 0.05, max_depth: int = 3,
                   seed: int = 42) -> Pipeline:
    """Preprocessing + model in ONE object, so training and serving can never disagree."""
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL),
    ])
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate, max_depth=max_depth,
        l2_regularization=1.0, random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def pick_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 on the validation set (never on test)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(pipe, threshold: float, X, y) -> dict:
    """Metrics for a fitted pipeline at a given threshold. Used by train and retrain."""
    proba = pipe.predict_proba(X)[:, 1]
    pred = proba >= threshold
    return {
        "test_roc_auc": float(roc_auc_score(y, proba)),
        "test_pr_auc": float(average_precision_score(y, proba)),
        "test_f1": float(f1_score(y, pred)),
        "test_precision": float(precision_score(y, pred)),
        "test_recall": float(recall_score(y, pred)),
        "threshold": float(threshold),
    }


def _log_mlflow(pipe, params, metrics, version):
    """Log to MLflow + model registry. Failure here must not break training."""
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("telco-churn")
        with mlflow.start_run(run_name=version):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag("model_version", version)
            kwargs = dict(registered_model_name="telco-churn", serialization_format="cloudpickle")
            try:  # MLflow 3 renamed artifact_path -> name
                mlflow.sklearn.log_model(pipe, name="model", **kwargs)
            except TypeError:
                mlflow.sklearn.log_model(pipe, artifact_path="model", **kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] MLflow logging failed: {exc}")


def train(data_path: Path | str = DATA_PATH, model_dir: Path | str = MODEL_DIR, seed: int = 42,
          max_iter: int = 300, track: bool = True,
          holdout_path: Path | str | None = None) -> dict:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_validated(data_path)  # raises if data violates the schema
    X, y = df[FEATURES], df[TARGET]

    # 60 / 20 / 20 stratified: fit / pick threshold / report once.
    # If a frozen holdout exists (retraining), reuse it so models stay comparable over time.
    if holdout_path and Path(holdout_path).exists():
        mask = df.index.isin(json.loads(Path(holdout_path).read_text()))
        X_test, y_test, X_tmp, y_tmp = X[mask], y[mask], X[~mask], y[~mask]
    else:
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    pipe = build_pipeline(max_iter=max_iter, seed=seed).fit(X_train, y_train)
    threshold = pick_threshold(y_val, pipe.predict_proba(X_val)[:, 1])
    metrics = evaluate(pipe, threshold, X_test, y_test)

    version = "v" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]
    artifact = {
        "pipeline": pipe, "threshold": threshold, "version": version,
        "features": FEATURES, "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, model_dir / "model.joblib")
    X_train.to_csv(model_dir / "reference.csv", index=False)  # baseline for drift checks
    (model_dir / "holdout_idx.json").write_text(json.dumps([int(i) for i in X_test.index]))
    (model_dir / "metrics.json").write_text(json.dumps({"version": version, **metrics}, indent=2))

    if track:
        _log_mlflow(pipe, {"seed": seed, "max_iter": max_iter, "n_train": len(X_train)},
                    metrics, version)
    return {"version": version, **metrics}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--no-track", action="store_true")
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.model_dir, max_iter=a.max_iter, track=not a.no_track), indent=2))
