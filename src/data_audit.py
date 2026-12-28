"""
data_audit.py  (PHASE 1 + leakage checks from PHASE 5)
======================================================
Load Dataset V1 and produce a transparent audit:
  * shape, dtypes, missing, duplicates
  * numerical / categorical split
  * target distributions, outliers (flagged, NOT removed)
  * positive / zero / negative / physically-invalid value checks
  * replicate / repeated-condition structure
  * provenance (synthetic / experimental / mixed)
  * leakage-risk detection (target-target redundancy, derived quantities,
    identifiers, provenance mixing)

Writes `dataset_audit.csv`.  All unusual-but-legitimate values are *flagged*
with a documented treatment, never silently dropped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as C
from .utils import get_logger

log = get_logger("data_audit")


def load_data(path: Path = C.DATA_PATH) -> pd.DataFrame:
    """Load the dataset from a configurable path with clear errors."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Set MGSN_DATA or place the CSV there."
        )
    df = pd.read_csv(path)
    log.info("Loaded %s -> %d rows x %d cols", path.name, df.shape[0], df.shape[1])
    return df


def _iqr_outliers(s: pd.Series) -> int:
    """Count 1.5*IQR outliers (reported only; not removed)."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < lo) | (s > hi)).sum())


def detect_leakage(df: pd.DataFrame) -> List[Dict]:
    """Quantitative leakage-risk checks. Returns list of finding dicts."""
    findings: List[Dict] = []

    # 1. Identifier columns -> memorisation risk
    for c in C.ID_COLS:
        if c in df.columns and df[c].is_unique:
            findings.append({
                "risk": "identifier_memorisation",
                "columns": c,
                "detail": f"'{c}' is unique per row; excluded from features.",
            })

    # 2. Provenance mixing
    if C.PROVENANCE_COL in df.columns:
        origins = df[C.PROVENANCE_COL].unique().tolist()
        findings.append({
            "risk": "provenance",
            "columns": C.PROVENANCE_COL,
            "detail": f"data_origin values = {origins}. "
                      + ("Single origin -> no synthetic/experimental mixing."
                         if len(origins) == 1
                         else "MIXED provenance -> keep provenance flag, do not "
                              "mix without tracking."),
        })

    # 3. Target-target redundancy (one response encoding another)
    resp = [c for c in C.RESPONSE_COLS if c in df.columns]
    corr = df[resp].corr().abs()
    seen = set()
    for i, a in enumerate(resp):
        for b in resp[i + 1:]:
            r = corr.loc[a, b]
            if r >= 0.999 and (a, b) not in seen:
                seen.add((a, b))
                findings.append({
                    "risk": "target_redundancy",
                    "columns": f"{a}|{b}",
                    "detail": f"|corr|={r:.4f} -> affine-equivalent. Never use one "
                              f"as a predictor of the other; both kept as separate "
                              f"targets only.",
                })

    # 4. Responses must not be used as features (documented policy)
    findings.append({
        "risk": "response_as_feature",
        "columns": ",".join(resp),
        "detail": "All electrochemical responses are correlated (Faraday / "
                  "Stern-Geary / chronopotentiometry). Features are restricted to "
                  f"experimental conditions {C.FEATURES} only.",
    })

    # 5. Replicates split across folds
    if all(c in df.columns for c in C.GROUP_COLS):
        gsize = df.groupby(C.GROUP_COLS).size()
        findings.append({
            "risk": "replicate_leakage",
            "columns": ",".join(C.GROUP_COLS),
            "detail": f"{gsize.shape[0]} unique conditions, "
                      f"{gsize.min()}-{gsize.max()} replicates each -> use "
                      f"GroupKFold by condition so replicates never span train/test.",
        })

    return findings


def audit_data(df: pd.DataFrame) -> Dict:
    """Run the full Phase-1 audit; return a report dict and write CSV."""
    C.ensure_dirs()
    rows: List[Dict] = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    for col in df.columns:
        s = df[col]
        rec = {
            "column": col,
            "dtype": str(s.dtype),
            "role": _role_of(col),
            "n_missing": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=True)),
            "kind": "numeric" if col in numeric_cols else "categorical",
        }
        if col in numeric_cols:
            rec.update({
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "n_zero": int((s == 0).sum()),
                "n_negative": int((s < 0).sum()),
                "n_outliers_iqr": _iqr_outliers(s.dropna()),
            })
        else:
            rec["categories"] = "|".join(map(str, s.dropna().unique()[:12]))
        rows.append(rec)

    audit_df = pd.DataFrame(rows)
    out = C.OUTPUT_DIR / "dataset_audit.csv"
    audit_df.to_csv(out, index=False)
    log.info("Wrote %s", out)

    report = {
        "path": str(C.DATA_PATH),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "numeric_cols": numeric_cols,
        "categorical_cols": cat_cols,
        "provenance": df[C.PROVENANCE_COL].value_counts().to_dict()
        if C.PROVENANCE_COL in df.columns else {},
        "proposed_features": C.FEATURES,
        "proposed_targets": list(C.TARGETS.keys()),
        "active_targets": C.ACTIVE_TARGETS,
        "leakage_findings": detect_leakage(df),
        "physically_invalid": _physical_checks(df),
    }
    _print_report(report, audit_df)
    return report


def _role_of(col: str) -> str:
    if col in C.ID_COLS:
        return "identifier (excluded)"
    if col == C.PROVENANCE_COL:
        return "provenance (excluded)"
    if col in C.CONSTANT_META_COLS:
        return "constant meta (excluded)"
    if col in C.INDEX_COLS:
        return "index (excluded)"
    if col in C.FEATURES:
        return "FEATURE"
    if col in C.TARGETS:
        return "TARGET"
    return "unused"


def _physical_checks(df: pd.DataFrame) -> List[Dict]:
    """Flag physically-invalid values (e.g. negative resistances/rates)."""
    flags: List[Dict] = []
    must_be_positive = [
        "Icorr_uA_cm2", "Rp_ohm_cm2", "mass_loss_g",
        "corrosion_rate_mm_yr", "degradation_pct",
    ]
    for c in must_be_positive:
        if c in df.columns:
            bad = int((df[c] <= 0).sum())
            if bad:
                flags.append({"column": c, "n_nonpositive": bad,
                              "treatment": "FLAGGED; excluded only from log-fit rows "
                                           "if present (none expected)."})
    return flags


def _print_report(report: Dict, audit_df: pd.DataFrame) -> None:
    log.info("=" * 68)
    log.info("DATASET V1 AUDIT  |  %d rows x %d cols  |  %d duplicate rows",
             report["n_rows"], report["n_cols"], report["n_duplicate_rows"])
    log.info("Provenance: %s", report["provenance"])
    if list(report["provenance"].keys()) == ["synthetic"]:
        log.warning("Dataset is FULLY SYNTHETIC -- metrics measure fidelity to the "
                    "generator, NOT experimental accuracy.")
    log.info("Proposed FEATURES : %s", report["proposed_features"])
    log.info("Active   TARGETS  : %s", report["active_targets"])
    log.info("-" * 68)
    for f in report["leakage_findings"]:
        log.info("LEAKAGE[%s] %s -> %s", f["risk"], f["columns"], f["detail"])
    if report["physically_invalid"]:
        log.warning("Physically-invalid flags: %s", report["physically_invalid"])
    else:
        log.info("No physically-invalid (non-positive) response values found.")
    log.info("=" * 68)
