from typing import get_args

import joblib
import numpy as np
import pandas as pd
import pytest

from churn.config import CATEGORY_VALUES, FEATURES
from churn.data import clean, load_raw, validate
from churn.schemas import CustomerIn
from tests.conftest import SAMPLE


def test_blank_total_charges_become_nan_and_validate():
    raw = load_raw()
    assert (raw["TotalCharges"].astype(str).str.strip() == "").any()  # the known quirk exists
    df = validate(clean(raw))
    assert df["TotalCharges"].isna().sum() > 0
    assert set(df["Churn"].unique()) == {0, 1}


def test_validation_rejects_unknown_category():
    df = clean(load_raw()).head(20).copy()
    df.loc[df.index[0], "Contract"] = "Weekly"
    with pytest.raises(Exception, match="Contract"):
        validate(df)


def test_pydantic_literals_match_pandera_categories():
    for col, allowed in CATEGORY_VALUES.items():
        assert set(get_args(CustomerIn.model_fields[col].annotation)) == set(allowed), col


def test_artifact_has_threshold_version_and_metrics(model_dir):
    art = joblib.load(model_dir / "model.joblib")
    assert 0 < art["threshold"] < 1 and art["version"].startswith("v")
    assert art["metrics"]["test_roc_auc"] > 0.75


def test_pipeline_handles_unseen_category_and_missing_values(model_dir):
    pipe = joblib.load(model_dir / "model.joblib")["pipeline"]
    row = pd.DataFrame([SAMPLE])[FEATURES]
    row.loc[0, "PaymentMethod"] = "Crypto"  # never seen in training
    row.loc[0, "TotalCharges"] = np.nan
    p = pipe.predict_proba(row)[0, 1]
    assert 0.0 <= p <= 1.0


def test_probabilities_in_unit_interval(model_dir):
    pipe = joblib.load(model_dir / "model.joblib")["pipeline"]
    df = clean(load_raw()).head(500)[FEATURES]
    p = pipe.predict_proba(df)[:, 1]
    assert p.min() >= 0 and p.max() <= 1
