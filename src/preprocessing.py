"""
preprocessing.py  (PHASE 2)
===========================
scikit-learn preprocessing built as a ColumnTransformer so it is:
  * leakage-safe  -- fitted only inside CV folds / on training data via Pipeline
  * reproducible  -- deterministic, no randomness
  * model-aware   -- `scale=True` for linear/GP/poly models; `scale=False`
                     for tree ensembles that do not need scaling

Categorical `electrolyte` -> OneHotEncoder (handle_unknown='ignore' so an
unseen electrolyte at predict time does not crash -- it maps to all-zeros and
is separately flagged as extrapolation by prediction.py).

The zero-concentration / Solid case is handled by keeping conc_M linear (never
logged) plus the `is_solid` flag from feature_engineering -- so no log(0).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC
from .utils import get_logger

log = get_logger("preprocessing")


def _ohe() -> OneHotEncoder:
    """Version-tolerant dense OneHotEncoder."""
    try:  # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """
    Return a ColumnTransformer for the engineered feature matrix.

    scale=True  : StandardScaler on numeric cols (linear/poly/GP).
    scale=False : numeric cols passed through (tree ensembles).

    Median imputation is included for robustness to future missing values even
    though Dataset V1 has none -- it costs nothing and keeps the saved pipeline
    valid for updated data.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(num_steps)

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", _ohe()),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, ENGINEERED_NUMERIC),
            ("cat", categorical, ENGINEERED_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre


def get_feature_names(fitted_pre: ColumnTransformer) -> list:
    """Human-readable feature names after fitting (incl. one-hot columns)."""
    try:
        return list(fitted_pre.get_feature_names_out())
    except Exception:  # pragma: no cover - defensive
        return ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL
