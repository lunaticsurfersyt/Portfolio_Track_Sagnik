"""
evaluate_models.py  (PHASE 4A + plots)
======================================
Standard (non-grouped) validation for context, plus the publication plots.

Produces:
  * model_comparison.csv            -- grouped-CV metrics, all candidates
  * cross_validation_predictions.csv-- grouped OOF (predicted vs observed)
  * plots: pred-vs-observed, residuals, model comparison

NOTE on interpretation: grouped OOF prevents replicate leakage but still
INTERPOLATES within the sampled condition space. It is NOT evidence of
generalisation to unseen experimental conditions -- that is tested separately
in robustness.py.
"""

from __future__ import annotations

from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_predict, cross_val_score

from . import config as C
from .utils import TargetTransform, get_logger, regression_metrics

log = get_logger("evaluate_models")


def write_model_comparison(results: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for r in results.values():
        rows.extend(r["comparison_rows"])
    df = pd.DataFrame(rows)
    out = C.OUTPUT_DIR / "model_comparison.csv"
    df.to_csv(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(df))
    return df


def write_oof_predictions(results: Dict[str, Dict], base: pd.DataFrame) -> pd.DataFrame:
    """Grouped out-of-fold predictions vs observed, for the chosen model."""
    frames = []
    key_cols = C.ID_COLS + C.GROUP_COLS
    for t, r in results.items():
        f = base[key_cols].copy()
        f["target"] = t
        f["unit"] = r["unit"]
        f["best_model"] = r["best_model"]
        f["observed"] = r["y_true_orig"]
        f["predicted_oof"] = r["oof_pred_orig"]
        f["residual"] = f["observed"] - f["predicted_oof"]
        frames.append(f)
    out_df = pd.concat(frames, ignore_index=True)
    out = C.OUTPUT_DIR / "cross_validation_predictions.csv"
    out_df.to_csv(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(out_df))
    return out_df


def standard_kfold_check(results: Dict[str, Dict], X: pd.DataFrame,
                         df: pd.DataFrame) -> None:
    """Non-grouped K-fold, logged for comparison with grouped CV.

    Uses a single KFold partition for out-of-fold predictions (cross_val_predict
    needs a partition) and RepeatedKFold only for the averaged R2 score.
    """
    kf = KFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_SEED)
    rkf = RepeatedKFold(n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS,
                        random_state=C.RANDOM_SEED)
    for t, r in results.items():
        tf = TargetTransform(r["transform"])
        y_work = tf.forward(df[t].to_numpy(float))
        pred = cross_val_predict(clone(r["pipeline"]), X, y_work, cv=kf)
        m = regression_metrics(df[t].to_numpy(float), tf.inverse(pred))
        rep_r2 = cross_val_score(clone(r["pipeline"]), X, y_work, cv=rkf,
                                 scoring="r2").mean()
        log.info("[random KFold] %-22s %-14s R2=%.4f (repeated R2=%.4f) RMSE=%.4f "
                 "-- interpolation only, NOT unseen-condition generalisation",
                 t, r["best_model"], m["R2"], rep_r2, m["RMSE"])


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pred_vs_obs(results: Dict[str, Dict]) -> None:
    n = len(results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows), squeeze=False)
    for ax, (t, r) in zip(axes.flat, results.items()):
        o, p = r["y_true_orig"], r["oof_pred_orig"]
        ax.scatter(o, p, s=18, alpha=0.6, edgecolor="k", linewidth=0.3)
        lo, hi = min(o.min(), p.min()), max(o.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        m = regression_metrics(o, p)
        ax.set_title(f"{t}\n{r['best_model']} | R2={m['R2']:.3f} RMSE={m['RMSE']:.3g}",
                     fontsize=9)
        ax.set_xlabel(f"Observed ({r['unit']})")
        ax.set_ylabel(f"Predicted ({r['unit']})")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Grouped out-of-fold: predicted vs observed (SYNTHETIC data)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "pred_vs_observed.png")


def plot_residuals(results: Dict[str, Dict]) -> None:
    n = len(results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows), squeeze=False)
    for ax, (t, r) in zip(axes.flat, results.items()):
        p = r["oof_pred_orig"]
        resid = r["y_true_orig"] - p
        ax.scatter(p, resid, s=18, alpha=0.6, edgecolor="k", linewidth=0.3)
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set_title(f"{t} residuals", fontsize=9)
        ax.set_xlabel(f"Predicted ({r['unit']})")
        ax.set_ylabel("Residual (obs - pred)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Residual analysis (grouped OOF, SYNTHETIC data)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "residuals.png")


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    targets = comparison["target"].unique()
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(targets)), 5))
    models = comparison["model"].unique()
    width = 0.8 / len(models)
    x = np.arange(len(targets))
    for i, mdl in enumerate(models):
        sub = comparison[comparison["model"] == mdl].set_index("target").reindex(targets)
        ax.bar(x + i * width, sub["R2"].values, width, label=mdl)
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels(targets, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Grouped-CV R2")
    ax.set_ylim(0, 1.0)
    ax.set_title("Model comparison by target (grouped CV, SYNTHETIC data)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, "model_comparison.png")


def _save(fig, name: str) -> None:
    out = C.OUTPUT_DIR / name
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)
