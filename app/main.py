"""FastAPI service: /health, /predict, /predict/batch, /drift."""
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from churn.drift import check_drift
from churn.predict import Predictor, read_request_log
from churn.schemas import CustomerIn, PredictionOut

MIN_DRIFT_ROWS = int(os.getenv("MIN_DRIFT_ROWS", "100"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor.load()  # once at startup, not per request
    yield


app = FastAPI(title="Telco Churn API", version="0.1.0", lifespan=lifespan)


def _predictor(request: Request) -> Predictor:
    return request.app.state.predictor


@app.get("/health")
def health(request: Request):
    p = _predictor(request)
    return {"status": "ok", "model_version": p.version, "threshold": p.threshold}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerIn, request: Request):
    return _predictor(request).predict(customer)


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(customers: list[CustomerIn], request: Request):
    if not 0 < len(customers) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 customers per batch")
    return _predictor(request).predict_batch(customers)


@app.get("/drift")
def drift(request: Request):
    """Compare logged live requests against the training-data reference."""
    p = _predictor(request)
    live = read_request_log(p.log_path) if p.log_path else pd.DataFrame()
    if len(live) < MIN_DRIFT_ROWS:
        return {"status": "insufficient_data", "n_requests": len(live), "required": MIN_DRIFT_ROWS}
    report = check_drift(pd.read_csv(p.reference_path), live)
    return {"status": "ok", "n_requests": len(live),
            "drifted_features": report.loc[report["status"] == "DRIFT", "feature"].tolist(),
            "report": report.assign(status=report["status"].astype(str)).fillna("").to_dict("records")}
