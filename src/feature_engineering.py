"""
feature_engineering.py  (PHASE 2 support)
=========================================
Builds the feature matrix X, the grouping vector (for group-aware CV), and a
feature dictionary -- all from experimental CONDITIONS only.

Deliberately conservative: with only `electrolyte`, `conc_M`, `immersion_h`
available, we add one physically meaningful flag (`is_solid`) and nothing that
would encode a target.  conc_M is kept linear; it is NOT log-transformed here
because it legitimately contains zero (Solid electrolyte) -- avoiding log(0).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .utils import get_logger

log = get_logger("feature_engineering")


def make_condition_id(df: pd.DataFrame) -> pd.Series:
    """Stable integer id per unique (electrolyte, conc_M, immersion_h)."""
    key = df[C.GROUP_COLS].astype(str).agg("|".join, axis=1)
    return key.astype("category").cat.codes


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """
    Return (X, groups, feature_dict).

    X preserves raw condition columns + engineered flags; the sklearn
    ColumnTransformer (preprocessing.py) handles encoding/scaling so the raw,
    human-readable values remain inspectable here.
    """
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Expected feature columns missing from data: {missing}")

    X = df[C.FEATURES].copy()

    # Engineered, leakage-free flag: Solid electrolyte == zero-concentration case.
    X["is_solid"] = (df["electrolyte"].astype(str).str.lower() == "solid").astype(int)

    groups = make_condition_id(df).to_numpy()

    feature_dict = {
        "electrolyte": {"kind": "categorical", "unit": "category",
                        "desc": "Electrolyte chemistry (NaCl/NaOH/KOH/Solid)"},
        "conc_M": {"kind": "numeric", "unit": "mol/L",
                   "desc": "Electrolyte molar concentration (0 for Solid)"},
        "immersion_h": {"kind": "numeric", "unit": "h",
                        "desc": "Immersion / exposure duration"},
        "is_solid": {"kind": "binary", "unit": "flag",
                     "desc": "1 if solid-electrolyte / zero-concentration case"},
    }
    log.debug("Built feature matrix: %s | %d unique groups",
              list(X.columns), len(np.unique(groups)))
    return X, groups, feature_dict


# Feature lists used by the preprocessing ColumnTransformer.
ENGINEERED_NUMERIC: List[str] = ["conc_M", "immersion_h", "is_solid"]
ENGINEERED_CATEGORICAL: List[str] = ["electrolyte"]
