"""Single source of truth for column names and allowed categorical values."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

YES_NO = ["Yes", "No"]
YES_NO_NOINET = ["Yes", "No", "No internet service"]

# SeniorCitizen is 0/1 in the raw data; we treat it as categorical.
CATEGORY_VALUES: dict[str, list] = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": [0, 1],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": YES_NO_NOINET,
    "OnlineBackup": YES_NO_NOINET,
    "DeviceProtection": YES_NO_NOINET,
    "TechSupport": YES_NO_NOINET,
    "StreamingTV": YES_NO_NOINET,
    "StreamingMovies": YES_NO_NOINET,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL = list(CATEGORY_VALUES)
FEATURES = CATEGORICAL + NUMERIC  # fixed column order used everywhere
