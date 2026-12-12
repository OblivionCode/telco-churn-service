"""Retrain a candidate and promote it ONLY if it is not worse than production on a frozen holdout.

    python -m churn.retrain --data data/Telco-Customer-Churn.csv
    python -m churn.retrain --data new_data.csv --min-delta 0.002 --track

How the gate works
- The holdout rows (models/holdout_idx.json) are frozen when the first model is trained and are
  never used for fitting or threshold selection by any later candidate.
- Production and candidate are both scored on those same rows, each with its own threshold.
- Candidate is promoted iff  candidate[metric] >= production[metric] + min_delta.
- On promotion the old model is archived under models/archive/<version>/ (instant rollback).
- Every run writes models/retrain_report.json, promoted or not.

New data must keep existing rows at the same row positions (append new rows at the end),
because the holdout is stored as row indices.
After a promotion, restart the API so it loads the new artifact.
"""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib

from churn.config import DATA_PATH, FEATURES, MODEL_DIR, TARGET
from churn.data import load_clean_validated
from churn.train import _log_mlflow, evaluate, train

ARTIFACT_FILES = ["model.joblib", "reference.csv", "metrics.json"]


def retrain(data_path=DATA_PATH, prod_dir=MODEL_DIR, seed: int = 43, max_iter: int = 300,
            metric: str = "test_roc_auc", min_delta: float = 0.0, track: bool = False) -> dict:
    prod_dir = Path(prod_dir)
    holdout = prod_dir / "holdout_idx.json"
    if not (prod_dir / "model.joblib").exists() or not holdout.exists():
        raise FileNotFoundError(
            f"No production model/holdout in {prod_dir}. Run `python -m churn.train` first.")

    prod = joblib.load(prod_dir / "model.joblib")
    df = load_clean_validated(data_path)
    mask = df.index.isin(json.loads(holdout.read_text()))
    prod_metrics = evaluate(
        prod["pipeline"], prod["threshold"], df.loc[mask, FEATURES], df.loc[mask, TARGET])

    with tempfile.TemporaryDirectory() as tmp:
        cand_res = train(data_path, tmp, seed=seed, max_iter=max_iter, track=False, holdout_path=holdout)
        cand_metrics = {k: v for k, v in cand_res.items() if k != "version"}
        promoted = cand_metrics[metric] >= prod_metrics[metric] + min_delta

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metric": metric, "min_delta": min_delta, "holdout_rows": int(mask.sum()),
            "production": {"version": prod["version"], **prod_metrics},
            "candidate": {"version": cand_res["version"], **cand_metrics},
            "promoted": bool(promoted),
        }
        if promoted:
            archive = prod_dir / "archive" / prod["version"]
            archive.mkdir(parents=True, exist_ok=True)
            for name in ARTIFACT_FILES:
                shutil.copy2(prod_dir / name, archive / name)
                shutil.copy2(Path(tmp) / name, prod_dir / name)
            report["archived_to"] = str(archive)
            if track:  # only promoted models get registered
                cand = joblib.load(prod_dir / "model.joblib")
                _log_mlflow(cand["pipeline"], {"seed": seed, "max_iter": max_iter, "retrain": True},
                            cand_metrics, cand["version"])

    (prod_dir / "retrain_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--prod-dir", default=str(MODEL_DIR))
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--metric", default="test_roc_auc")
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--track", action="store_true")
    a = ap.parse_args()
    r = retrain(a.data, a.prod_dir, a.seed, a.max_iter, a.metric, a.min_delta, a.track)
    print(json.dumps(r, indent=2))
    print(f"\nDECISION: {'PROMOTED' if r['promoted'] else 'REJECTED (production unchanged)'} "
          f"| prod {r['production'][a.metric]:.4f} vs candidate {r['candidate'][a.metric]:.4f}")
