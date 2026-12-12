import pandas as pd

from churn.drift import check_drift, psi_numeric


def _ref(model_dir):
    return pd.read_csv(model_dir / "reference.csv")


def test_no_drift_on_resample_of_reference(model_dir):
    ref = _ref(model_dir)
    report = check_drift(ref, ref.sample(1000, replace=True, random_state=1))
    assert (report["status"] != "DRIFT").all()


def test_drift_detected_when_tenure_collapses(model_dir):
    ref = _ref(model_dir)
    cur = ref.sample(1000, replace=True, random_state=1).copy()
    cur["tenure"] = (cur["tenure"] * 0.3).round().astype(int)
    report = check_drift(ref, cur).set_index("feature")
    assert report.loc["tenure", "status"] == "DRIFT"


def test_psi_is_zero_for_identical_samples():
    s = pd.Series(range(1000), dtype=float)
    assert psi_numeric(s, s) < 1e-9
