"""Feature drift: Population Stability Index (PSI) + KS test, reference vs. recent traffic.

PSI rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
KS p-values are reported for information only: with large samples they flag tiny shifts.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from churn.config import CATEGORICAL, NUMERIC

EPS = 1e-4


def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))  # bins from the reference
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()), key=str)
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, psi_threshold: float = 0.2) -> pd.DataFrame:
    rows = []
    for col in NUMERIC:
        rows.append({"feature": col, "type": "numeric",
                     "psi": psi_numeric(reference[col], current[col]),
                     "ks_pvalue": float(ks_2samp(reference[col].dropna(), current[col].dropna()).pvalue)})
    for col in CATEGORICAL:
        rows.append({"feature": col, "type": "categorical",
                     "psi": psi_categorical(reference[col], current[col]), "ks_pvalue": np.nan})
    out = pd.DataFrame(rows)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.1, psi_threshold, np.inf],
                           labels=["stable", "moderate", "DRIFT"])
    return out.sort_values("psi", ascending=False).reset_index(drop=True)
