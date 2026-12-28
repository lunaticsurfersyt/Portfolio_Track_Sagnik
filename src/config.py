"""
config.py
=========
Central, single-source-of-truth configuration for the Mg-10Sn (Dataset V1)
machine-learning pipeline.

NOTHING about the schema is hard-coded elsewhere -- every module imports from
here so the pipeline can be re-pointed at an updated dataset by editing this
file (or the MGSN_* environment variables) alone.

IMPORTANT SCIENTIFIC NOTE
-------------------------
Dataset V1 (`Mg10Sn_synthetic_dataset.csv`) is ENTIRELY SYNTHETIC
(`data_origin == 'synthetic'` for all rows).  Any metric produced by this
pipeline describes how well a model reproduces the *synthetic data generator*
-- it is NOT evidence of real-world experimental accuracy.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Paths (all configurable via environment variables)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = Path(
    os.environ.get("MGSN_DATA", PROJECT_ROOT / "data" / "Mg10Sn_synthetic_dataset.csv")
)
OUTPUT_DIR = Path(os.environ.get("MGSN_OUTPUT", PROJECT_ROOT / "outputs"))
MODEL_DIR = Path(os.environ.get("MGSN_MODELS", PROJECT_ROOT / "models"))

# --------------------------------------------------------------------------- #
# Schema  (verified against Dataset V1 during the Phase-1 audit)
# --------------------------------------------------------------------------- #
ID_COLS = ["coupon_id"]                       # unique identifier -> never a feature
PROVENANCE_COL = "data_origin"                # synthetic / experimental / mixed
CONSTANT_META_COLS = ["alloy"]                # constant in V1 (Mg-10Sn)
INDEX_COLS = ["replicate"]                    # within-condition index -> not a feature

# Experimental *conditions* = the only legitimate predictors.
CATEGORICAL_FEATURES = ["electrolyte"]
NUMERIC_FEATURES = ["conc_M", "immersion_h"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# A unique experimental "condition" (used for group-aware CV / leakage control).
GROUP_COLS = ["electrolyte", "conc_M", "immersion_h"]

FEATURE_UNITS = {
    "electrolyte": "category",
    "conc_M": "mol/L",
    "immersion_h": "h",
}

# --------------------------------------------------------------------------- #
# Targets -- each modelled INDEPENDENTLY.
#   transform: "log10"  -> positive, skewed response (back-transform = 10**y)
#              "identity"-> signed voltage (NEVER log-transformed)
# --------------------------------------------------------------------------- #
TARGETS = {
    "Ecorr_V":              {"unit": "V",          "transform": "identity"},
    "Icorr_uA_cm2":         {"unit": "uA/cm^2",    "transform": "log10"},
    "Rp_ohm_cm2":           {"unit": "ohm.cm^2",   "transform": "log10"},
    "mass_loss_g":          {"unit": "g",          "transform": "log10"},
    "corrosion_rate_mm_yr": {"unit": "mm/yr",      "transform": "log10"},
    "degradation_pct":      {"unit": "%",          "transform": "log10",
                             "note": "~106.5 x mass_loss_g (affine-redundant in V1)"},
    "E_chrono_1uA_V":       {"unit": "V",          "transform": "identity"},
    "E_chrono_2uA_V":       {"unit": "V",          "transform": "identity"},
    "E_chrono_5uA_V":       {"unit": "V",          "transform": "identity"},
    "E_chrono_10uA_V":      {"unit": "V",          "transform": "identity"},
}

# All measured electrochemical responses.  None of these may ever be used as a
# predictor for another (they encode each other -> target leakage).
RESPONSE_COLS = list(TARGETS.keys())

# Default subset to run end-to-end (override with MGSN_TARGETS="a,b,c").
_default_targets = [
    "Icorr_uA_cm2",
    "corrosion_rate_mm_yr",
    "degradation_pct",
    "Ecorr_V",
    "E_chrono_10uA_V",
]
ACTIVE_TARGETS = [
    t.strip()
    for t in os.environ.get("MGSN_TARGETS", ",".join(_default_targets)).split(",")
    if t.strip() in TARGETS
]

# --------------------------------------------------------------------------- #
# Cross-validation / model-selection settings
# --------------------------------------------------------------------------- #
CV_FOLDS = 5
CV_REPEATS = 5
GROUP_CV_FOLDS = 5
# Final model is chosen by this metric on GROUPED CV (original units), NOT test.
SELECTION_METRIC = "rmse"          # one of {"rmse", "mae", "r2"}
SELECTION_ON_GROUPED = True


def ensure_dirs() -> None:
    """Create output/model directories if missing (idempotent)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
