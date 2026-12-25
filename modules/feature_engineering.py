"""Leak-Free Feature Engineering for Time-Series Demand Forecasting."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


LAG_PERIODS: Tuple[int, ...] = (1, 7, 14, 28)
ROLLING_WINDOWS: Tuple[int, ...] = (7, 14, 28)


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add deterministic calendar/time features (no target leakage)."""
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    out["day_of_week"] = dt.dt.dayofweek.astype(int)
    out["day_of_month"] = dt.dt.day.astype(int)
    out["month"] = dt.dt.month.astype(int)
    out["quarter"] = dt.dt.quarter.astype(int)
    out["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Cyclical encodings help linear models capture seasonality smoothly
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    return out


def build_single_series_features(
    daily_df: pd.DataFrame,
    target_col: str = "quantity",
    date_col: str = "date",
    lags: Tuple[int, ...] = LAG_PERIODS,
    rolling_windows: Tuple[int, ...] = ROLLING_WINDOWS,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly leak-free lag, rolling, and calendar features for a daily demand series.

    Every rolling statistic is computed on target.shift(1), guaranteeing that no
    information from day t (or the future) leaks into the features predicting day t.
    """
    out = daily_df.sort_values(date_col).copy().reset_index(drop=True)
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce").fillna(0.0)

    out = add_calendar_features(out, date_col=date_col)
    feature_cols = [
        "day_of_week", "day_of_month", "is_weekend", "dow_sin", "dow_cos",
    ]
    # Include annual seasonality cyclical features only when >= 1 full year of history exists
    # to avoid spurious out-of-sample linear extrapolation on partial-year datasets.
    if len(out) >= 365:
        feature_cols.extend(["month_sin", "month_cos"])

    # Lag features (strictly past values)
    for lag in lags:
        if len(out) > lag + 5:
            col = f"lag_{lag}"
            out[col] = out[target_col].shift(lag)
            feature_cols.append(col)

    # Shifted rolling features (computed on shift(1) to prevent leakage)
    past = out[target_col].shift(1)
    for w in rolling_windows:
        if len(out) > w + 5:
            mean_col = f"rolling_mean_{w}"
            out[mean_col] = past.rolling(window=w, min_periods=max(2, w // 2)).mean()
            feature_cols.append(mean_col)
            if w in (7, 14):
                std_col = f"rolling_std_{w}"
                out[std_col] = past.rolling(window=w, min_periods=max(2, w // 2)).std().fillna(0.0)
                feature_cols.append(std_col)

    return out, feature_cols


def build_feature_row_for_future_date(
    history_dates: List[pd.Timestamp],
    history_values: List[float],
    next_date: pd.Timestamp,
    time_index: float,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Construct a single leak-free feature row for recursive multi-step forecasting."""
    row = {
        "day_of_week": int(next_date.dayofweek),
        "day_of_month": int(next_date.day),
        "month": int(next_date.month),
        "quarter": int(next_date.quarter),
        "week_of_year": int(next_date.isocalendar().week),
        "is_weekend": int(next_date.dayofweek >= 5),
        "dow_sin": float(np.sin(2 * np.pi * next_date.dayofweek / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * next_date.dayofweek / 7.0)),
        "month_sin": float(np.sin(2 * np.pi * next_date.month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * next_date.month / 12.0)),
        "time_index": float(time_index),
    }

    n = len(history_values)
    for col in feature_cols:
        if col.startswith("lag_"):
            lag = int(col.split("_")[1])
            row[col] = float(history_values[-lag]) if n >= lag else float(np.mean(history_values))
        elif col.startswith("rolling_mean_"):
            w = int(col.split("_")[2])
            window = history_values[-w:] if n >= 1 else [0.0]
            row[col] = float(np.mean(window))
        elif col.startswith("rolling_std_"):
            w = int(col.split("_")[2])
            window = history_values[-w:] if n >= 2 else [0.0]
            row[col] = float(np.std(window, ddof=1)) if len(window) >= 2 else 0.0

    return pd.DataFrame([{c: row.get(c, 0.0) for c in feature_cols}])
