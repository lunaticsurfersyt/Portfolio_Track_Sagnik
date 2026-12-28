"""
prediction.py  (PHASE 7)
========================
Prediction interface + candidate ranking.

A saved bundle (models/trained_models.joblib) carries, per target:
    pipeline, transform, unit, sigma_work (predictive 1-sigma on working scale),
    and the training-data ranges needed for the in-range / extrapolation flags.

For each prediction we report:
    * predicted value (ORIGINAL units)
    * unit
    * 95% uncertainty interval (native model std when available, else the
      grouped-CV residual sigma -- clearly a rough estimate)
    * in_range     : condition within the per-feature training range?
    * regime       : 'interpolation' vs 'extrapolation'

The ranking objective is CONFIGURABLE (e.g. minimise corrosion_rate_mm_yr); no
single "best material" is hard-coded.

Honesty guard: a numerical prediction outside the training range is explicitly
labelled extrapolation and must not be treated as reliable.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from . import config as C
from .feature_engineering import build_features
from .utils import TargetTransform, get_logger

log = get_logger("prediction")


# --------------------------------------------------------------------------- #
# Native per-model uncertainty (preferred over the residual-sigma fallback)
# --------------------------------------------------------------------------- #
def _native_std_work(pipeline, Xrow) -> np.ndarray | None:
    """Return 1-sigma on the WORKING scale if the estimator supports it."""
    est = pipeline.named_steps.get("est")
    pre = pipeline.named_steps.get("pre")
    if est is None or pre is None:
        return None
    Xt = pre.transform(Xrow)
    # Gaussian process
    if hasattr(est, "predict") and est.__class__.__name__ == "GaussianProcessRegressor":
        _, std = est.predict(Xt, return_std=True)
        return std
    # Tree ensembles: spread across estimators
    if hasattr(est, "estimators_"):
        try:
            preds = np.stack([t.predict(Xt) for t in np.ravel(est.estimators_)])
            return preds.std(axis=0)
        except Exception:
            return None
    return None


def predict_conditions(bundle: Dict, conditions: pd.DataFrame,
                       targets: Sequence[str] = None) -> pd.DataFrame:
    """
    Predict all (or selected) targets for a table of experimental conditions.
    `conditions` must contain columns: electrolyte, conc_M, immersion_h.
    """
    targets = targets or list(bundle["targets"].keys())
    Xc, _, _ = build_features(conditions)
    ranges = bundle["feature_ranges"]
    seen_el = set(bundle["seen_electrolytes"])

    out = conditions.copy().reset_index(drop=True)
    # in-range / regime flags (shared across targets -- depend only on inputs)
    in_range, regime = [], []
    for _, row in conditions.reset_index(drop=True).iterrows():
        ok = True
        for f in C.NUMERIC_FEATURES:
            lo, hi = ranges[f]
            if not (lo <= row[f] <= hi):
                ok = False
        el_ok = str(row["electrolyte"]) in seen_el
        in_range.append(bool(ok and el_ok))
        regime.append("interpolation" if (ok and el_ok) else "extrapolation")
    out["in_training_range"] = in_range
    out["regime"] = regime

    for t in targets:
        info = bundle["targets"][t]
        tf = TargetTransform(info["transform"])
        pipe = info["pipeline"]
        mean_work = pipe.predict(Xc)
        # Predictive sigma: the grouped-CV residual sigma is the generalisation-
        # error floor (tree-ensemble spread alone collapses to ~0 at seen
        # points and understates uncertainty). Combine in quadrature with any
        # native model std so intervals are never degenerate.
        floor = float(info["sigma_work"])
        native = _native_std_work(pipe, Xc)
        if native is None:
            std_work = np.full(len(Xc), floor)
        else:
            std_work = np.sqrt(np.square(native) + floor ** 2)
        lo_work = mean_work - 1.96 * std_work
        hi_work = mean_work + 1.96 * std_work
        out[f"{t}_pred"] = tf.inverse(mean_work)
        out[f"{t}_lo95"] = tf.inverse(lo_work)
        out[f"{t}_hi95"] = tf.inverse(hi_work)
        out[f"{t}_unit"] = info["unit"]
    return out


# --------------------------------------------------------------------------- #
# Candidate generation + configurable ranking
# --------------------------------------------------------------------------- #
def generate_candidates(bundle: Dict, immersion_h: float = 96.0) -> pd.DataFrame:
    """Enumerate electrolyte x concentration combos seen in training, at a
    chosen immersion time."""
    combos = bundle["seen_electrolyte_conc"]
    rows = [{"electrolyte": el, "conc_M": c, "immersion_h": immersion_h}
            for el, c in combos]
    return pd.DataFrame(rows)


def rank_candidates(bundle: Dict, candidates: pd.DataFrame, objective: str,
                    minimise: bool = True) -> pd.DataFrame:
    """
    Rank candidate conditions by a user-defined objective target.

    objective : target column name (e.g. 'corrosion_rate_mm_yr')
    minimise  : True to prefer small values (e.g. corrosion rate), else maximise.
    """
    if objective not in bundle["targets"]:
        raise KeyError(f"Objective '{objective}' not among trained targets "
                       f"{list(bundle['targets'])}")
    preds = predict_conditions(bundle, candidates, targets=[objective])
    preds = preds.sort_values(f"{objective}_pred", ascending=minimise).reset_index(drop=True)
    preds.insert(0, "rank", np.arange(1, len(preds) + 1))
    preds["objective"] = objective
    preds["direction"] = "minimise" if minimise else "maximise"
    return preds


def write_candidate_predictions(bundle: Dict, objective: str = "corrosion_rate_mm_yr",
                                immersion_h: float = 96.0) -> pd.DataFrame:
    """Produce candidate_predictions.csv (full multi-target table + ranking)."""
    cands = generate_candidates(bundle, immersion_h=immersion_h)
    full = predict_conditions(bundle, cands)          # all targets
    if objective in bundle["targets"]:
        order = full.sort_values(f"{objective}_pred").index
        full = full.loc[order].reset_index(drop=True)
        full.insert(0, "rank_by_" + objective, np.arange(1, len(full) + 1))
    out = C.OUTPUT_DIR / "candidate_predictions.csv"
    full.to_csv(out, index=False)
    log.info("Wrote %s (%d candidates, objective=%s)", out, len(full), objective)
    return full
