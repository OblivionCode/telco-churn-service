import pytest
from fastapi.testclient import TestClient

from churn.train import train

SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7,
    "TotalCharges": 190.5,
}


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    train(model_dir=d, max_iter=30, track=False)  # tiny model: fast tests
    return d


@pytest.fixture()
def client(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_dir / "model.joblib"))
    monkeypatch.setenv("LOG_PATH", str(tmp_path / "preds.jsonl"))
    with TestClient(__import__("app.main", fromlist=["app"]).app) as c:
        yield c
