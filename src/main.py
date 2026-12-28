"""
main.py  (PHASE 8/9/10 orchestration)
=====================================
Run the complete pipeline end-to-end:

    python -m src.main                      # from inside mg_sn_ai_v1/
    python -m src.main --objective corrosion_rate_mm_yr --immersion 96

Phases: audit -> train -> evaluate -> robustness -> explainability ->
save bundle -> candidate predictions -> summary figure.

All outputs land in the configurable OUTPUT_DIR / MODEL_DIR (see config.py).
Everything is logged; nothing is fabricated; synthetic provenance is stated.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np

from . import config as C
from . import data_audit, evaluate_models, explainability, prediction, robustness
from .feature_engineering import build_features
from .train_models import train_all
from .utils import get_logger

log = get_logger("main")


def plot_distributions(df) -> None:
    """Publication plot: distributions of conditions + targets."""
    cols = ["conc_M", "immersion_h"] + C.ACTIVE_TARGETS
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.6 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        data = df[c].to_numpy(float)
        logx = c in C.TARGETS and C.TARGETS[c]["transform"] == "log10"
        if logx and np.all(data > 0):
            ax.hist(np.log10(data), bins=25, color="teal", alpha=0.8)
            ax.set_xlabel(f"log10({c})")
        else:
            ax.hist(data, bins=25, color="slateblue", alpha=0.8)
            unit = C.TARGETS.get(c, {}).get("unit", C.FEATURE_UNITS.get(c, ""))
            ax.set_xlabel(f"{c} ({unit})")
        ax.set_ylabel("count")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Dataset V1 distributions (SYNTHETIC data)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = C.OUTPUT_DIR / "dataset_distributions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def plot_summary(results, comparison) -> None:
    """model_results.png -- compact predicted-vs-observed grid for chosen models."""
    evaluate_models.plot_pred_vs_obs(results)  # already writes pred_vs_observed
    # Mirror into the required filename `model_results.png`.
    n = len(results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows), squeeze=False)
    from .utils import regression_metrics
    for ax, (t, r) in zip(axes.flat, results.items()):
        o, p = r["y_true_orig"], r["oof_pred_orig"]
        ax.scatter(o, p, s=16, alpha=0.6, edgecolor="k", linewidth=0.3)
        lo, hi = min(o.min(), p.min()), max(o.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        m = regression_metrics(o, p)
        ax.set_title(f"{t} | {r['best_model']}\nR2={m['R2']:.3f}", fontsize=9)
        ax.set_xlabel(f"Observed ({r['unit']})")
        ax.set_ylabel(f"Predicted ({r['unit']})")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Mg-10Sn V1 model results: grouped OOF predicted vs observed "
                 "(SYNTHETIC)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = C.OUTPUT_DIR / "model_results.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def build_bundle(results, df) -> dict:
    """Assemble the deployable bundle with everything needed to predict later."""
    ranges = {f: (float(df[f].min()), float(df[f].max())) for f in C.NUMERIC_FEATURES}
    combos = sorted({(str(e), float(c))
                     for e, c in zip(df["electrolyte"], df["conc_M"])})
    bundle = {
        "schema_version": "mg_sn_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": str(C.DATA_PATH),
        "provenance": df[C.PROVENANCE_COL].value_counts().to_dict(),
        "features": C.FEATURES,
        "feature_units": C.FEATURE_UNITS,
        "feature_ranges": ranges,
        "seen_electrolytes": sorted(df["electrolyte"].unique().tolist()),
        "seen_electrolyte_conc": combos,
        "random_seed": C.RANDOM_SEED,
        "targets": {},
    }
    for t, r in results.items():
        bundle["targets"][t] = {
            "pipeline": r["pipeline"],
            "transform": r["transform"],
            "unit": r["unit"],
            "best_model": r["best_model"],
            "sigma_work": r["sigma_work"],
            "selection_metric": r["selection_metric"],
            "selection_score": r["selection_score"],
        }
    return bundle


def write_metadata(bundle, results, df) -> None:
    meta = {
        "schema_version": bundle["schema_version"],
        "created_utc": bundle["created_utc"],
        "data_path": bundle["data_path"],
        "n_rows": int(df.shape[0]),
        "provenance": bundle["provenance"],
        "WARNING": "Dataset is synthetic; metrics reflect fidelity to the data "
                   "generator, not experimentally validated accuracy.",
        "features": bundle["features"],
        "feature_units": bundle["feature_units"],
        "feature_ranges": bundle["feature_ranges"],
        "selection_metric": C.SELECTION_METRIC,
        "selection_on": "grouped CV (GroupKFold by condition), original units",
        "targets": {
            t: {"unit": r["unit"], "transform": r["transform"],
                "best_model": r["best_model"],
                "selection_score": round(r["selection_score"], 5),
                "sigma_work": round(r["sigma_work"], 6)}
            for t, r in results.items()
        },
        "limitations": [
            "Single alloy (Mg-10Sn): unseen Sn-composition generalisation untestable.",
            "Only 3 concentrations per electrolyte: weak concentration extrapolation.",
            "All data synthetic: no experimental validation.",
        ],
    }
    out = C.OUTPUT_DIR / "model_metadata.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log.info("Wrote %s", out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mg-10Sn V1 ML pipeline")
    ap.add_argument("--data", default=None, help="override dataset path")
    ap.add_argument("--objective", default="corrosion_rate_mm_yr",
                    help="target to rank candidates by")
    ap.add_argument("--immersion", type=float, default=96.0,
                    help="immersion time (h) for candidate ranking")
    ap.add_argument("--maximise", action="store_true",
                    help="maximise the objective instead of minimising")
    args = ap.parse_args()

    if args.data:
        C.DATA_PATH = type(C.DATA_PATH)(args.data)
    C.ensure_dirs()

    log.info("########## PHASE 1: DATA AUDIT ##########")
    df = data_audit.load_data(C.DATA_PATH)
    data_audit.audit_data(df)

    log.info("########## FEATURES ##########")
    X, groups, feat_dict = build_features(df)

    log.info("########## PHASE 3+4: TRAIN & SELECT (grouped CV) ##########")
    results = train_all(df, X, groups)

    log.info("########## PHASE 4A: EVALUATION ##########")
    comparison = evaluate_models.write_model_comparison(results)
    evaluate_models.write_oof_predictions(results, df)
    evaluate_models.standard_kfold_check(results, X, df)

    log.info("########## PHASE 4B/C/D: ROBUSTNESS ##########")
    robustness.run_robustness(results, df, X)

    log.info("########## PHASE 6: EXPLAINABILITY ##########")
    explainability.run_explainability(results, df, X)

    log.info("########## PLOTS ##########")
    plot_distributions(df)
    evaluate_models.plot_residuals(results)
    evaluate_models.plot_model_comparison(comparison)
    plot_summary(results, comparison)

    log.info("########## PHASE 9: SAVE BUNDLE ##########")
    bundle = build_bundle(results, df)
    joblib.dump(bundle, C.MODEL_DIR / "trained_models.joblib")
    log.info("Wrote %s", C.MODEL_DIR / "trained_models.joblib")
    # Preprocessing is embedded in each pipeline; also save the (unfitted)
    # builder spec separately for transparency.
    joblib.dump({"note": "preprocessing is embedded per-pipeline in the bundle; "
                         "this file documents the builder settings.",
                 "numeric": ["conc_M", "immersion_h", "is_solid"],
                 "categorical": ["electrolyte"]},
                C.MODEL_DIR / "preprocessing_pipeline.joblib")
    write_metadata(bundle, results, df)

    log.info("########## PHASE 7: CANDIDATE PREDICTIONS ##########")
    if args.objective in bundle["targets"]:
        prediction.write_candidate_predictions(
            bundle, objective=args.objective, immersion_h=args.immersion)
        ranked = prediction.rank_candidates(
            bundle, prediction.generate_candidates(bundle, args.immersion),
            objective=args.objective, minimise=not args.maximise)
        log.info("Top candidates (%s, %s):\n%s", args.objective,
                 "maximise" if args.maximise else "minimise",
                 ranked.head(5).to_string(index=False))
    else:
        log.warning("Objective '%s' not trained; skipping candidate ranking.",
                    args.objective)

    log.info("########## DONE ##########")
    log.info("Outputs -> %s", C.OUTPUT_DIR)
    log.info("Models  -> %s", C.MODEL_DIR)


if __name__ == "__main__":
    main()
