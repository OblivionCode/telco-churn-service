"""Demo: show the drift check stays quiet on normal traffic and fires on shifted traffic.

    python scripts/simulate_drift.py
"""
import numpy as np
import pandas as pd

from churn.config import MODEL_DIR
from churn.drift import check_drift


def main(seed: int = 0, n: int = 1000):
    ref = pd.read_csv(MODEL_DIR / "reference.csv")
    rng = np.random.default_rng(seed)

    normal = ref.sample(n, replace=True, random_state=seed).reset_index(drop=True)

    shifted = normal.copy()  # a "bad quarter": newer customers, pricier plans, more month-to-month
    shifted["tenure"] = (shifted["tenure"] * 0.4).round().astype(int)
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] + 20
    shifted["TotalCharges"] = shifted["tenure"] * shifted["MonthlyCharges"]  # keep consistent
    flip = rng.random(n) < 0.5
    shifted.loc[flip, "Contract"] = "Month-to-month"

    for name, df in [("NORMAL traffic (control)", normal), ("SHIFTED traffic", shifted)]:
        report = check_drift(ref, df)
        print(f"\n=== {name} ===")
        print(report.head(6).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("Drifted features:", report.loc[report["status"] == "DRIFT", "feature"].tolist() or "none")


if __name__ == "__main__":
    main()
