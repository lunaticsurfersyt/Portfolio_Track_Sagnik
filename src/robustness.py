"""
robustness.py  (PHASE 4B/C/D)
=============================
Condition-based, leakage-aware generalisation tests. Unlike random K-fold,
these hold out whole *conditions* and ask: can the model predict a regime it
never saw?

Implemented where the data supports it:
  * EXTRAPOLATE immersion time  -- train <= 48 h, test {72, 96} h
  * UNSEEN concentration        -- hold out the middle conc of each electrolyte
  * UNSEEN electrolyte          -- leave-one-electrolyte-out

Explicitly reported limitations (Dataset V1):
  * UNSEEN Sn composition is IMPOSSIBLE -- only one alloy (Mg-10Sn) exists.
  * Concentrations are sparse (3 per electrolyte), so concentration
    extrapolation is weakly supported.

Writes robustness_results.csv and a held-out-conditions plot.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from . import config as C
from .utils import TargetTransform, get_logger, regression_metrics

log = get_logger("robustness")


def _eval_split(pipe, tf, X, y_orig, train_mask, test_mask):
    if train_mask.sum() < 5 or test_mask.sum() < 3:
        return None
    p = clone(pipe)
    p.fit(X[train_mask], tf.forward(y_orig[train_mask]))
    pred = tf.inverse(p.predict(X[test_mask]))
    return regression_metrics(y_orig[test_mask], pred), pred


def run_robustness(results: Dict[str, Dict], df: pd.DataFrame,
                   X: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    stored = {}  # (test, target) -> (obs, pred) for plotting

    immersion = df["immersion_h"].to_numpy()
    electro = df["electrolyte"].to_numpy()

    for t, r in results.items():
        tf = TargetTransform(r["transform"])
        y = df[t].to_numpy(float)
        pipe = r["pipeline"]

        # --- D: extrapolate to the two longest immersion times ------------- #
        hi_times = sorted(np.unique(immersion))[-2:]
        tr = ~np.isin(immersion, hi_times)
        te = np.isin(immersion, hi_times)
        res = _eval_split(pipe, tf, X, y, tr, te)
        if res:
            m, pred = res
            rows.append({"test": f"Extrapolate immersion {hi_times}",
                         "type": "extrapolation", "target": f"{t} ({r['unit']})",
                         "model": r["best_model"], "n_test": int(te.sum()),
                         **{k: round(v, 5) for k, v in m.items()}})
            stored[("extrap_immersion", t)] = (y[te], pred)

        # --- C: unseen middle concentration per electrolyte ---------------- #
        mid_mask = np.zeros(len(df), bool)
        for el in np.unique(electro):
            concs = sorted(df.loc[electro == el, "conc_M"].unique())
            if len(concs) >= 3:
                mid = concs[len(concs) // 2]
                mid_mask |= (electro == el) & (df["conc_M"].to_numpy() == mid)
        if mid_mask.sum() >= 3:
            res = _eval_split(pipe, tf, X, y, ~mid_mask, mid_mask)
            if res:
                m, pred = res
                rows.append({"test": "Unseen mid-concentration",
                             "type": "interpolation(conc)", "target": f"{t} ({r['unit']})",
                             "model": r["best_model"], "n_test": int(mid_mask.sum()),
                             **{k: round(v, 5) for k, v in m.items()}})
                stored[("unseen_conc", t)] = (y[mid_mask], pred)

        # --- B: leave-one-electrolyte-out (hardest extrapolation) ---------- #
        for el in np.unique(electro):
            te = electro == el
            res = _eval_split(pipe, tf, X, y, ~te, te)
            if res:
                m, pred = res
                rows.append({"test": f"Unseen electrolyte={el}",
                             "type": "extrapolation", "target": f"{t} ({r['unit']})",
                             "model": r["best_model"], "n_test": int(te.sum()),
                             **{k: round(v, 5) for k, v in m.items()}})

    out_df = pd.DataFrame(rows)
    out = C.OUTPUT_DIR / "robustness_results.csv"
    out_df.to_csv(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(out_df))

    _log_limitations(df)
    _plot_heldout(stored)
    return out_df


def _log_limitations(df: pd.DataFrame) -> None:
    if df["alloy"].nunique() == 1:
        log.warning("LIMITATION: only alloy '%s' present -> unseen-Sn-composition "
                    "generalisation CANNOT be tested with Dataset V1.",
                    df["alloy"].iloc[0])
    per_el = df.groupby("electrolyte")["conc_M"].nunique()
    log.warning("LIMITATION: concentrations per electrolyte = %s -> concentration "
                "extrapolation is only weakly supported.", per_el.to_dict())


def _plot_heldout(stored: Dict) -> None:
    if not stored:
        return
    items = list(stored.items())
    n = len(items)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows), squeeze=False)
    for ax, ((test, t), (obs, pred)) in zip(axes.flat, items):
        ax.scatter(obs, pred, s=20, alpha=0.7, edgecolor="k", linewidth=0.3)
        lo, hi = min(obs.min(), pred.min()), max(obs.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        m = regression_metrics(obs, pred)
        ax.set_title(f"{test}\n{t} | R2={m['R2']:.3f}", fontsize=8)
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Performance on HELD-OUT conditions (SYNTHETIC data)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = C.OUTPUT_DIR / "heldout_conditions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)
