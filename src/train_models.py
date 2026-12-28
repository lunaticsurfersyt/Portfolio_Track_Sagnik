"""
train_models.py  (PHASE 3 + model selection from PHASE 4)
=========================================================
Builds the candidate model zoo and trains ONE independent regressor per target.

Each candidate is a full sklearn Pipeline:  preprocessing -> estimator, with
model-appropriate preprocessing (scaling for linear/poly/GP, none for trees).

Model selection:
  * metric computed by GROUPED cross-validation (GroupKFold by condition) in
    ORIGINAL units (targets back-transformed) -- never the test set.
  * `DummyRegressor` baseline is always included so we can tell whether a model
    beats "predict the mean".
  * A complex model is chosen only if it actually wins on the selection metric.

Targets are fit on their working scale (log10 or identity); metrics are always
reported back in original units.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from . import config as C
from .preprocessing import build_preprocessor
from .utils import TargetTransform, get_logger, regression_metrics

log = get_logger("train_models")

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False
    log.warning("xgboost not available -- skipping XGBoost candidate (optional).")


def _needs_scaling(name: str) -> bool:
    return name in {"Ridge", "Poly2+Ridge", "GaussianProcess"}


def build_model_zoo(n_samples: int) -> Dict[str, Pipeline]:
    """Return {name: pipeline}. GP included (n is small); XGB if installed."""
    seed = C.RANDOM_SEED
    zoo: Dict[str, Pipeline] = {}

    def wrap(name, est):
        zoo[name] = Pipeline([("pre", build_preprocessor(_needs_scaling(name))),
                              ("est", est)])

    wrap("Dummy", DummyRegressor(strategy="mean"))
    wrap("Ridge", Ridge(alpha=1.0, random_state=seed))
    wrap("Poly2+Ridge", Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=1.0, random_state=seed)),
    ]))
    wrap("RandomForest", RandomForestRegressor(
        n_estimators=400, random_state=seed, n_jobs=-1))
    wrap("ExtraTrees", ExtraTreesRegressor(
        n_estimators=400, random_state=seed, n_jobs=-1))
    wrap("GradBoost", GradientBoostingRegressor(random_state=seed))

    # Gaussian Process: appropriate only for small n (kernel matrix is n x n).
    if n_samples <= 2000:
        kernel = (ConstantKernel(1.0) * RBF(length_scale=1.0)
                  + WhiteKernel(noise_level=0.1))
        wrap("GaussianProcess", GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, alpha=1e-6,
            n_restarts_optimizer=2, random_state=seed))
    else:
        log.info("n=%d too large for GP -- skipping.", n_samples)

    if _HAS_XGB:
        wrap("XGBoost", XGBRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, random_state=seed,
            n_jobs=-1, verbosity=0))
    return zoo


def _grouped_oof(pipe: Pipeline, X, y_work, groups, tf: TargetTransform):
    """Grouped-CV out-of-fold predictions in ORIGINAL units."""
    from sklearn.base import clone

    n_groups = len(np.unique(groups))
    n_splits = min(C.GROUP_CV_FOLDS, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y_work), np.nan)
    for tr, te in gkf.split(X, y_work, groups):
        p = clone(pipe)
        p.fit(X.iloc[tr], y_work[tr])
        oof[te] = tf.inverse(p.predict(X.iloc[te]))
    return oof


def train_target(target: str, df: pd.DataFrame, X: pd.DataFrame,
                 groups: np.ndarray) -> Dict:
    """
    Train & compare all candidates for one target.
    Returns a result dict incl. the fitted best pipeline (refit on all data).
    """
    from sklearn.base import clone

    meta = C.TARGETS[target]
    tf = TargetTransform(meta["transform"])
    y_orig = df[target].to_numpy(dtype=float)

    # Guard: log10 needs strictly positive values.
    if meta["transform"] == "log10" and np.any(y_orig <= 0):
        raise ValueError(f"{target}: non-positive values block log10 transform.")
    y_work = tf.forward(y_orig)

    zoo = build_model_zoo(len(y_work))
    rows: List[Dict] = []
    best_name, best_score, best_oof = None, None, None

    for name, pipe in zoo.items():
        try:
            oof = _grouped_oof(clone(pipe), X, y_work, groups, tf)
            m = regression_metrics(y_orig, oof)          # original units
            rows.append({"target": f"{target} ({meta['unit']})", "model": name,
                         **{k: round(v, 5) for k, v in m.items()}})
            score = m[C.SELECTION_METRIC.upper()]
            better = (score > best_score) if C.SELECTION_METRIC == "r2" \
                else (best_score is None or score < best_score)
            if best_name is None or better:
                best_name, best_score, best_oof = name, score, oof
        except Exception as e:  # keep going if one model fails
            log.warning("%s / %s failed: %s", target, name, e)

    # Refit chosen model on ALL data (for deployment / final predictions).
    best_pipe = clone(zoo[best_name])
    best_pipe.fit(X, y_work)

    # Residual std on the WORKING scale -> fallback predictive sigma.
    # tf.forward is identity for signed voltages and log10 for positive targets;
    # both best_oof and y_orig are strictly positive for log10 targets.
    resid_work = tf.forward(best_oof) - tf.forward(y_orig)
    sigma_work = float(np.nanstd(resid_work))

    log.info("%-22s best=%-14s %s=%.4f", target, best_name,
             C.SELECTION_METRIC, best_score)

    return {
        "target": target,
        "unit": meta["unit"],
        "transform": meta["transform"],
        "best_model": best_name,
        "selection_metric": C.SELECTION_METRIC,
        "selection_score": float(best_score),
        "sigma_work": sigma_work,          # 1-sigma on working scale
        "comparison_rows": rows,
        "oof_pred_orig": best_oof,         # grouped OOF, original units
        "y_true_orig": y_orig,
        "pipeline": best_pipe,
        "all_pipelines": {n: clone(p) for n, p in zoo.items()},
    }


def train_all(df: pd.DataFrame, X: pd.DataFrame, groups: np.ndarray,
              targets: List[str] = None) -> Dict[str, Dict]:
    targets = targets or C.ACTIVE_TARGETS
    results = {}
    for t in targets:
        log.info("Training target: %s", t)
        results[t] = train_target(t, df, X, groups)
    return results
