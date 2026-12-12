"""Loading, cleaning and validating the Telco data."""
from pathlib import Path

import pandas as pd

try:  # pandera >= 0.24 moved the pandas API
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa

from churn.config import CATEGORY_VALUES, DATA_PATH, ID_COL, TARGET


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known quirks of the raw file.

    - TotalCharges has blank strings (new customers, tenure == 0) -> NaN, imputed in the pipeline.
    - Churn is Yes/No -> 1/0.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df.drop(columns=[ID_COL], errors="ignore")


def build_schema():
    cols = {c: pa.Column(checks=pa.Check.isin(v)) for c, v in CATEGORY_VALUES.items()}
    cols["tenure"] = pa.Column(int, pa.Check.ge(0))
    cols["MonthlyCharges"] = pa.Column(float, pa.Check.ge(0))
    cols["TotalCharges"] = pa.Column(float, pa.Check.ge(0), nullable=True)
    cols[TARGET] = pa.Column(int, pa.Check.isin([0, 1]))
    return pa.DataFrameSchema(cols, strict=False, coerce=False)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raises pandera.errors.SchemaError(s) on unexpected columns/values/ranges."""
    return build_schema().validate(df, lazy=True)


def load_clean_validated(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return validate(clean(load_raw(path)))

