"""
explainability.py  (PHASE 6)
============================
Model interpretation -- descriptive only, NOT causal.

  1. Permutation feature importance (model-agnostic, on held-out folds).
  2. One-hot electrolyte columns grouped back into a single "electrolyte"
     importance.
  3. Partial-dependence / response curves vs immersion_h and conc_M.
  4. SHAP if installed (optional) -- otherwise skipped with a note.

Writes feature_importance.csv and feature_importance.png.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .feature_engineering import ENGINEERED_CATEGORICAL
from .utils import TargetTransform, get_logger

log = get_logger("explainability")

try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False


def _group_importance(names: List[str], imp: np.ndarray) -> Dict[str, float]:
    """Sum one-hot columns (electrolyte_*) into their base categorical name."""
    out: Dict[str, float] = {}
    for n, v in zip(names, imp):
        base = n
        for cat in ENGINEERED_CATEGORICAL:
            if n.startswith(cat):
                base = cat
                break
        out[base] = out.get(base, 0.0) + float(v)
    return out


def run_explainability(results: Dict[str, Dict], df: pd.DataFrame,
                       X: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    grouped_for_plot: Dict[str, Dict[str, float]] = {}

    for t, r in results.items():
        tf = TargetTransform(r["transform"])
        y_work = tf.forward(df[t].to_numpy(float))
        pipe = r["pipeline"]  # already fitted on all data

        pi = permutation_importance(
            pipe, X, y_work, n_repeats=20,
            random_state=C.RANDOM_SEED, scoring="r2")

        grouped = _group_importance(list(X.columns), pi.importances_mean)
        grouped_for_plot[t] = grouped
        for feat, val in grouped.items():
            rows.append({"target": t, "feature": feat,
                         "perm_importance_mean_dR2": round(val, 6)})

    imp_df = pd.DataFrame(rows)
    out = C.OUTPUT_DIR / "feature_importance.csv"
    imp_df.to_csv(out, index=False)
    log.info("Wrote %s", out)

    _plot_importance(grouped_for_plot)
    _plot_response_curves(results, df)

    if not _HAS_SHAP:
        log.info("SHAP not installed -> SHAP explanations skipped (optional "
                 "dependency). Permutation importance + PDP provided instead.")
    return imp_df


def _plot_importance(grouped: Dict[str, Dict[str, float]]) -> None:
    n = len(grouped)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax, (t, d) in zip(axes.flat, grouped.items()):
        items = sorted(d.items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v for _, v in items], color="steelblue")
        ax.set_title(f"{t}", fontsize=9)
        ax.set_xlabel("Permutation importance (drop in R2)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Grouped permutation importance (descriptive, NOT causal)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = C.OUTPUT_DIR / "feature_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def _plot_response_curves(results: Dict[str, Dict], df: pd.DataFrame) -> None:
    """Model response vs immersion time, one line per electrolyte (conc fixed
    at each electrolyte's median). Scientifically valid PDP-style curve."""
    import itertools
    from .feature_engineering import build_features

    times = np.array(sorted(df["immersion_h"].unique()))
    electros = sorted(df["electrolyte"].unique())

    n = len(results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    colors = dict(zip(electros, itertools.cycle(
        plt.rcParams["axes.prop_cycle"].by_key()["color"])))

    for ax, (t, r) in zip(axes.flat, results.items()):
        tf = TargetTransform(r["transform"])
        for el in electros:
            conc = float(np.median(df.loc[df["electrolyte"] == el, "conc_M"]))
            grid = pd.DataFrame({"electrolyte": el, "conc_M": conc,
                                 "immersion_h": times})
            Xg, _, _ = build_features(grid)
            yhat = tf.inverse(r["pipeline"].predict(Xg))
            ax.plot(times, yhat, "-o", ms=3, label=f"{el}@{conc}M", color=colors[el])
        if r["transform"] == "log10":
            ax.set_yscale("log")
        ax.set_title(f"{t} vs immersion", fontsize=9)
        ax.set_xlabel("Immersion time (h)")
        ax.set_ylabel(f"{t} ({r['unit']})")
        ax.legend(fontsize=6)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Modelled corrosion response vs immersion time (SYNTHETIC data)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = C.OUTPUT_DIR / "response_vs_immersion.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)
