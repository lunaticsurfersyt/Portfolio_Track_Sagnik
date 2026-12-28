"""
utils.py
========
Small shared helpers: logging, target transforms, and metric computation.
Keeping these in one place avoids duplicating logic across modules.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a module logger configured once (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# Target transforms
#   forward : original -> working scale (what the model fits)
#   inverse : working scale -> original units (for reporting / metrics)
# --------------------------------------------------------------------------- #
class TargetTransform:
    """Invertible transform for a single target, driven by config metadata.

    "log10"   : y_work = log10(y)          ; y = 10**y_work   (positive targets)
    "identity": y_work = y                  ; y = y_work       (signed voltages)
    """

    def __init__(self, kind: str):
        if kind not in ("log10", "identity"):
            raise ValueError(f"Unknown transform '{kind}'")
        self.kind = kind

    def forward(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.kind == "log10":
            if np.any(y <= 0):
                raise ValueError(
                    "log10 transform requires strictly positive values; "
                    "found non-positive entries."
                )
            return np.log10(y)
        return y

    def inverse(self, y_work: np.ndarray) -> np.ndarray:
        y_work = np.asarray(y_work, dtype=float)
        if self.kind == "log10":
            return np.power(10.0, y_work)
        return y_work


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """R2, RMSE, MAE in whatever units the inputs are provided in."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }
