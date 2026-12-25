"""Demand Forecasting Pipeline (Linear Regression baseline + Random Forest primary).

Uses strictly chronological train/test splits, leak-free lag/rolling features,
and real evaluation metrics (MAE, RMSE, R², WAPE). Refuses to fabricate models
when historical data is insufficient.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modules.data_preprocessing import aggregate_daily_demand
from modules.feature_engineering import (
    build_feature_row_for_future_date,
    build_single_series_features,
)
from utils.helpers import MODELS_DIR
from utils.metrics import evaluate_predictions

MIN_DAYS_FOR_ML = 30
MIN_NONZERO_DAYS_FOR_ML = 5


def _build_models(random_state: int = 42) -> Dict[str, Any]:
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _recursive_forecast(
    model: Any,
    history_dates: List[pd.Timestamp],
    history_values: List[float],
    horizon_days: int,
    feature_cols: List[str],
    start_time_index: float,
) -> pd.DataFrame:
    """Generate day-by-day future forecasts recursively up to horizon_days."""
    dates_buf = list(history_dates)
    vals_buf = list(history_values)
    last_date = dates_buf[-1]

    preds = []
    for step in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=step)
        x_row = build_feature_row_for_future_date(
            history_dates=dates_buf,
            history_values=vals_buf,
            next_date=next_date,
            time_index=start_time_index + step - 1,
            feature_cols=feature_cols,
        )
        raw_pred = float(model.predict(x_row)[0])
        pred = max(0.0, raw_pred)
        preds.append({"date": next_date, "predicted_demand": round(pred, 3), "is_forecast": True})
        dates_buf.append(next_date)
        vals_buf.append(pred)

    return pd.DataFrame(preds)


def train_and_forecast_series(
    daily_df: pd.DataFrame,
    horizons: tuple = (7, 15, 30),
    test_ratio: float = 0.2,
    save_label: Optional[str] = None,
    target_col: str = "quantity",
    date_col: str = "date",
) -> Dict[str, Any]:
    """Train Linear Regression & Random Forest on a daily demand series chronologically.

    Returns a structured dictionary with status, metrics, validation predictions,
    future forecast DataFrame (up to max(horizons)), horizon totals, and explanation.
    """
    if daily_df is None or daily_df.empty:
        return {
            "status": "insufficient_data",
            "reason": "No sales records exist for this selection.",
            "n_days": 0,
            "n_nonzero_days": 0,
        }

    df = daily_df[[date_col, target_col]].copy().sort_values(date_col).reset_index(drop=True)
    df[date_col] = pd.to_datetime(df[date_col])
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0)

    n_days = int(len(df))
    n_nonzero = int((df[target_col] > 0).sum())

    if n_days < MIN_DAYS_FOR_ML:
        return {
            "status": "insufficient_data",
            "reason": (
                f"Only {n_days} day(s) of history available. "
                f"At least {MIN_DAYS_FOR_ML} days are required for reliable chronological ML training."
            ),
            "n_days": n_days,
            "n_nonzero_days": n_nonzero,
            "historical_avg_daily": round(float(df[target_col].mean()), 3),
        }

    if n_nonzero < MIN_NONZERO_DAYS_FOR_ML:
        return {
            "status": "insufficient_data",
            "reason": (
                f"Only {n_nonzero} day(s) with positive sales observed. "
                f"At least {MIN_NONZERO_DAYS_FOR_ML} active sales days are needed to avoid degenerate forecasts."
            ),
            "n_days": n_days,
            "n_nonzero_days": n_nonzero,
            "historical_avg_daily": round(float(df[target_col].mean()), 3),
        }

    feat_df, feature_cols = build_single_series_features(df, target_col=target_col, date_col=date_col)
    model_df = feat_df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    if len(model_df) < 16:
        return {
            "status": "insufficient_data",
            "reason": (
                f"After constructing lag/rolling features, only {len(model_df)} usable training row(s) remain "
                "(need at least 16)."
            ),
            "n_days": n_days,
            "n_nonzero_days": n_nonzero,
            "historical_avg_daily": round(float(df[target_col].mean()), 3),
        }

    # Strict chronological train/test split (no shuffling!)
    test_size = max(7, int(round(len(model_df) * test_ratio)))
    if len(model_df) - test_size < 10:
        test_size = max(5, len(model_df) // 3)
    split_idx = len(model_df) - test_size

    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df[target_col].values
    X_test, y_test = test_df[feature_cols], test_df[target_col].values

    models = _build_models()
    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    test_preds_df = pd.DataFrame({
        "date": test_df[date_col].values,
        "actual": y_test,
    })

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        pred = np.clip(mdl.predict(X_test), 0.0, None)
        test_preds_df[name] = np.round(pred, 3)
        metrics[name] = evaluate_predictions(y_test, pred)

    # Pick primary model by lowest RMSE on chronological holdout
    best_model_name = min(
        metrics.keys(),
        key=lambda k: metrics[k]["rmse"] if metrics[k]["rmse"] is not None else float("inf"),
    )

    # Refit both models on full engineered dataset for future forecasting
    X_full, y_full = model_df[feature_cols], model_df[target_col].values
    full_models = _build_models()
    max_horizon = max(horizons)
    history_dates = list(df[date_col])
    history_values = list(df[target_col].astype(float))
    next_time_index = float(len(feat_df))

    forecasts_by_model: Dict[str, pd.DataFrame] = {}
    horizon_totals: Dict[str, Dict[int, float]] = {}

    for name, mdl in full_models.items():
        mdl.fit(X_full, y_full)
        fc_df = _recursive_forecast(
            model=mdl,
            history_dates=history_dates,
            history_values=history_values,
            horizon_days=max_horizon,
            feature_cols=feature_cols,
            start_time_index=next_time_index,
        )
        forecasts_by_model[name] = fc_df
        horizon_totals[name] = {
            h: round(float(fc_df["predicted_demand"].head(h).sum()), 2)
            for h in horizons
        }

    # Feature importances from Random Forest
    rf_model = full_models["Random Forest"]
    feature_importance = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(feature_cols, rf_model.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    saved_path = None
    if save_label:
        safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in save_label)
        saved_path = str(MODELS_DIR / f"{safe_label}_forecast_models.joblib")
        joblib.dump(
            {
                "models": full_models,
                "feature_cols": feature_cols,
                "best_model_name": best_model_name,
                "metrics": metrics,
            },
            saved_path,
        )

    return {
        "status": "ok",
        "n_days": n_days,
        "n_nonzero_days": n_nonzero,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_date": test_df[date_col].iloc[0].strftime("%Y-%m-%d"),
        "feature_cols": feature_cols,
        "metrics": metrics,
        "best_model": best_model_name,
        "test_predictions": test_preds_df,
        "history": df.rename(columns={date_col: "date", target_col: "actual"}),
        "forecasts": forecasts_by_model,
        "horizon_totals": horizon_totals,
        "feature_importance": feature_importance,
        "saved_model_path": saved_path,
        "reason": None,
    }


def forecast_product(
    sales_df: pd.DataFrame,
    product_id: str,
    horizons: tuple = (7, 15, 30),
) -> Dict[str, Any]:
    """Convenience wrapper to aggregate and forecast a single product_id."""
    daily = aggregate_daily_demand(sales_df, product_id=product_id, fill_missing_days=True)
    result = train_and_forecast_series(daily, horizons=horizons)
    result["product_id"] = product_id
    return result


def build_portfolio_forecast_table(
    sales_df: pd.DataFrame,
    max_ml_products: int = 40,
    lookback_days: int = 60,
) -> pd.DataFrame:
    """Compute demand summary & 7/15/30-day estimates across all products.

    Runs actual ML forecasting (Random Forest vs Linear Regression) for the top
    `max_ml_products` by sales volume that have sufficient history. Remaining products
    use a transparent historical daily-velocity baseline and are explicitly tagged
    so users always know which rows are ML forecasts vs historical averages.
    """
    if sales_df.empty:
        return pd.DataFrame()

    max_date = sales_df["date"].max()
    min_date = sales_df["date"].min()
    total_span_days = max(1, (max_date - min_date).days + 1)
    recent_cutoff = max_date - pd.Timedelta(days=30)
    prior_cutoff = max_date - pd.Timedelta(days=60)

    grouped = sales_df.groupby("product_id", as_index=False).agg(
        total_units_sold=("quantity", "sum"),
        active_sales_days=("date", "nunique"),
        first_sale_date=("date", "min"),
        last_sale_date=("date", "max"),
    )
    if "revenue" in sales_df.columns:
        rev = sales_df.groupby("product_id", as_index=False)["revenue"].sum().rename(columns={"revenue": "total_revenue"})
        grouped = grouped.merge(rev, on="product_id", how="left")

    # Recent 30d vs prior 30d velocity
    recent_df = sales_df.loc[sales_df["date"] > recent_cutoff].groupby("product_id")["quantity"].sum().rename("units_last_30d")
    prior_df = (
        sales_df.loc[(sales_df["date"] > prior_cutoff) & (sales_df["date"] <= recent_cutoff)]
        .groupby("product_id")["quantity"]
        .sum()
        .rename("units_prior_30d")
    )
    grouped = grouped.merge(recent_df, on="product_id", how="left").merge(prior_df, on="product_id", how="left")
    grouped["units_last_30d"] = grouped["units_last_30d"].fillna(0.0)
    grouped["units_prior_30d"] = grouped["units_prior_30d"].fillna(0.0)

    # Product lifespan days (at least 1, capped at total span)
    lifespan_days = (max_date - grouped["first_sale_date"]).dt.days + 1
    grouped["observed_days"] = lifespan_days.clip(lower=1, upper=total_span_days)
    grouped["avg_daily_historical"] = (grouped["total_units_sold"] / grouped["observed_days"]).round(4)

    # Recent daily velocity (uses 30-day window or observed days if newer)
    eff_recent_days = grouped["observed_days"].clip(upper=30)
    grouped["recent_daily_velocity"] = (grouped["units_last_30d"] / eff_recent_days).round(4)

    # Trend % comparing last 30d vs prior 30d
    grouped["demand_trend_pct"] = np.where(
        grouped["units_prior_30d"] > 0,
        ((grouped["units_last_30d"] - grouped["units_prior_30d"]) / grouped["units_prior_30d"]) * 100.0,
        np.where(grouped["units_last_30d"] > 0, 100.0, 0.0),
    ).round(1)

    # Baseline forecast = recent weighted average (60% recent 30d velocity + 40% historical avg)
    baseline_daily = (0.6 * grouped["recent_daily_velocity"] + 0.4 * grouped["avg_daily_historical"]).clip(lower=0.0)
    grouped["forecast_7d"] = (baseline_daily * 7).round(1)
    grouped["forecast_15d"] = (baseline_daily * 15).round(1)
    grouped["forecast_30d"] = (baseline_daily * 30).round(1)
    grouped["avg_daily_forecast"] = baseline_daily.round(4)
    grouped["forecast_method"] = "Historical Velocity Baseline"
    grouped["model_rmse"] = np.nan
    grouped["model_mae"] = np.nan

    # Run genuine ML forecasting for top volume products with enough history
    eligible = grouped.sort_values("total_units_sold", ascending=False).head(max_ml_products)
    for idx, row in eligible.iterrows():
        pid = row["product_id"]
        if row["observed_days"] < MIN_DAYS_FOR_ML or row["active_sales_days"] < MIN_NONZERO_DAYS_FOR_ML:
            continue
        res = forecast_product(sales_df, pid, horizons=(7, 15, 30))
        if res["status"] == "ok":
            best = res["best_model"]
            ht = res["horizon_totals"][best]
            grouped.at[idx, "forecast_7d"] = round(ht[7], 1)
            grouped.at[idx, "forecast_15d"] = round(ht[15], 1)
            grouped.at[idx, "forecast_30d"] = round(ht[30], 1)
            grouped.at[idx, "avg_daily_forecast"] = round(ht[30] / 30.0, 4)
            grouped.at[idx, "forecast_method"] = f"{best} (ML)"
            grouped.at[idx, "model_rmse"] = res["metrics"][best]["rmse"]
            grouped.at[idx, "model_mae"] = res["metrics"][best]["mae"]

    return grouped.sort_values("forecast_30d", ascending=False).reset_index(drop=True)
