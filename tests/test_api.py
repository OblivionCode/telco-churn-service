from tests.conftest import SAMPLE


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_version"].startswith("v")


def test_predict_ok(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["churn_prediction"], bool)


def test_predict_accepts_missing_total_charges(client):
    r = client.post("/predict", json={**SAMPLE, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


def test_predict_rejects_bad_input(client):
    assert client.post("/predict", json={**SAMPLE, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "tenure": -3}).status_code == 422
    bad = {k: v for k, v in SAMPLE.items() if k != "gender"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json=[SAMPLE, {**SAMPLE, "tenure": 60, "Contract": "Two year"}])
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_drift_endpoint_needs_enough_data_then_reports(client, monkeypatch):
    assert client.get("/drift").json()["status"] == "insufficient_data"
    shifted = [{**SAMPLE, "tenure": 1, "MonthlyCharges": 110.0, "TotalCharges": 110.0}] * 120
    client.post("/predict/batch", json=shifted)
    out = client.get("/drift").json()
    assert out["status"] == "ok" and "tenure" in out["drifted_features"]
