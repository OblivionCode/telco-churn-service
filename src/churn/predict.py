"""Load the serving artifact, score customers, and log every request for drift monitoring."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from churn.config import FEATURES, LOG_PATH, MODEL_DIR
from churn.schemas import CustomerIn


def to_frame(customers: list[CustomerIn]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
    # All-None column would be object dtype and break the numeric imputer
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


class Predictor:
    def __init__(self, artifact: dict, model_path: Path, log_path: Path | None = None):
        self.pipeline = artifact["pipeline"]
        self.threshold: float = artifact["threshold"]
        self.version: str = artifact["version"]
        self.metrics: dict = artifact.get("metrics", {})
        self.model_path = Path(model_path)
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_path: str | Path | None = None, log_path: str | Path | None = None):
        model_path = Path(model_path or os.getenv("MODEL_PATH", MODEL_DIR / "model.joblib"))
        log_path = log_path or os.getenv("LOG_PATH", LOG_PATH)
        return cls(joblib.load(model_path), model_path, Path(log_path) if log_path else None)

    @property
    def reference_path(self) -> Path:
        return self.model_path.parent / "reference.csv"

    def predict_proba(self, df: pd.DataFrame):
        return self.pipeline.predict_proba(df[FEATURES])[:, 1]

    def predict_batch(self, customers: list[CustomerIn]) -> list[dict]:
        df = to_frame(customers)
        probas = self.predict_proba(df)
        out = [
            {"churn_probability": float(p), "churn_prediction": bool(p >= self.threshold),
             "threshold": self.threshold, "model_version": self.version}
            for p in probas
        ]
        self._log(df, out)
        return out

    def predict(self, customer: CustomerIn) -> dict:
        return self.predict_batch([customer])[0]

    def _log(self, df: pd.DataFrame, outputs: list[dict]) -> None:
        if not self.log_path:
            return
        ts = datetime.now(timezone.utc).isoformat()
        rows = df.astype(object).where(df.notna(), None).to_dict("records")
        lines = [
            json.dumps({"ts": ts, "features": r, "probability": o["churn_probability"],
                        "model_version": o["model_version"]})
            for r, o in zip(rows, outputs, strict=True)
        ]
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write("\n".join(lines) + "\n")


def read_request_log(log_path: Path | str) -> pd.DataFrame:
    """Logged requests as a feature DataFrame (empty if no log yet)."""
    p = Path(log_path)
    if not p.exists():
        return pd.DataFrame(columns=FEATURES)
    rows = [json.loads(line)["features"] for line in p.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows, columns=FEATURES)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df
