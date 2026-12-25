"""Evaluation metrics for demand forecasting models."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    """Compute R² safely; returns None when fewer than 2 samples or zero target variance."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.std(y_true) == 0:
        return None
    return float(r2_score(y_true, y_pred))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    """Weighted Absolute Percentage Error (safer than MAPE when zeros occur in demand)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return None
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def evaluate_predictions(y_true, y_pred) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, R², WAPE, and sample count for a set of predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"mae": None, "rmse": None, "r2": None, "wape": None, "n_samples": 0}
    return {
        "mae": round(compute_mae(yt, yp), 4),
        "rmse": round(compute_rmse(yt, yp), 4),
        "r2": round(r2, 4) if (r2 := compute_r2(yt, yp)) is not None else None,
        "wape": round(wape, 2) if (wape := compute_wape(yt, yp)) is not None else None,
        "n_samples": int(len(yt)),
    }
