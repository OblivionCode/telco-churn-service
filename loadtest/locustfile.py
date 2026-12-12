"""Load test for the churn API.

    pip install -r requirements-loadtest.txt
    uvicorn app.main:app --port 8000            # in another terminal
    locust -f loadtest/locustfile.py --headless -u 20 -r 5 -t 60s \
           --host http://localhost:8000 --csv loadtest/results/local
Open the Locust web UI instead by dropping --headless/-u/-r/-t and visiting http://localhost:8089.
"""
import json
import random
from pathlib import Path

from locust import HttpUser, between, task

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "example.json").read_text())
CONTRACTS = ["Month-to-month", "One year", "Two year"]


def random_customer() -> dict:
    c = dict(SAMPLE)
    c["tenure"] = random.randint(0, 72)
    c["MonthlyCharges"] = round(random.uniform(18, 118), 2)
    c["TotalCharges"] = round(c["tenure"] * c["MonthlyCharges"], 2)
    c["Contract"] = random.choice(CONTRACTS)
    return c


class ChurnUser(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(10)
    def predict(self):
        self.client.post("/predict", json=random_customer(), name="/predict")

    @task(2)
    def predict_batch(self):
        self.client.post("/predict/batch", json=[random_customer() for _ in range(10)],
                         name="/predict/batch (10)")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
