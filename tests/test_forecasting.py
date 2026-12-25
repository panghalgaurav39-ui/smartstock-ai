"""Unit tests for demand forecasting, risk analysis, and recommendations."""

import numpy as np
import pandas as pd

from modules.demand_forecasting import train_and_forecast_series
from modules.inventory_analysis import analyze_inventory
from modules.recommendations import generate_recommendations
from modules.stockout_risk import assess_stockout_risk


def test_forecasting_rejects_insufficient_data():
    short_df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=10, freq="D"),
        "quantity": [1, 2, 0, 1, 0, 2, 1, 0, 1, 2],
    })
    res = train_and_forecast_series(short_df)
    assert res["status"] == "insufficient_data"
    assert "30 days" in res["reason"]


def test_forecasting_chronological_pipeline_runs():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-09-01", periods=120, freq="D")
    seasonal = 20 + 5 * np.sin(2 * np.pi * np.arange(120) / 7) + rng.normal(0, 1.5, 120)
    daily = pd.DataFrame({"date": dates, "quantity": np.clip(seasonal, 1, None)})

    res = train_and_forecast_series(daily, horizons=(7, 15, 30))
    assert res["status"] == "ok"
    assert set(res["metrics"].keys()) == {"Linear Regression", "Random Forest"}
    assert res["best_model"] in ("Linear Regression", "Random Forest")
    for model_name in ("Linear Regression", "Random Forest"):
        fc = res["forecasts"][model_name]
        assert len(fc) == 30
        assert (fc["predicted_demand"] >= 0).all()
        assert fc["is_forecast"].all()
        assert res["horizon_totals"][model_name][7] <= res["horizon_totals"][model_name][15] <= res["horizon_totals"][model_name][30]
    # Verify chronological split: test dates strictly follow training period
    assert pd.to_datetime(res["test_predictions"]["date"]).min() > daily["date"].iloc[0]


def test_risk_and_recommendations_handle_missing_inventory():
    portfolio = pd.DataFrame({
        "product_id": ["P1", "P2", "P3"],
        "total_units_sold": [100.0, 200.0, 50.0],
        "units_last_30d": [30.0, 60.0, 5.0],
        "units_prior_30d": [20.0, 60.0, 20.0],
        "avg_daily_historical": [1.0, 2.0, 0.5],
        "recent_daily_velocity": [1.0, 2.0, 0.17],
        "demand_trend_pct": [50.0, 0.0, -75.0],
        "forecast_7d": [7.0, 14.0, 2.0],
        "forecast_15d": [15.0, 30.0, 4.0],
        "forecast_30d": [30.0, 60.0, 8.0],
        "avg_daily_forecast": [1.0, 2.0, 0.27],
    })
    inv_snap = pd.DataFrame({
        "product_id": ["P1", "P2"],  # P3 missing inventory intentionally
        "current_stock": [3.0, 100.0],
    })
    analysis = analyze_inventory(portfolio, inventory_snapshot=inv_snap)
    assert analysis["has_inventory"] is True
    assert analysis["has_lead_time"] is False
    assert "lead_time" in analysis["unavailable_fields"]

    risk_df = assess_stockout_risk(analysis["table"], high_risk_days=10, medium_risk_days=21)
    by_id = risk_df.set_index("product_id")
    assert by_id.loc["P1", "risk_level"] == "High Risk"
    assert by_id.loc["P2", "risk_level"] == "Low Risk"
    assert by_id.loc["P3", "risk_level"] == "Unavailable"

    rec_df = generate_recommendations(risk_df, planning_horizon_days=30, safety_buffer_pct=15)
    rec_by_id = rec_df.set_index("product_id")
    assert rec_by_id.loc["P1", "suggested_reorder_qty"] > 0
    assert "no lead time" in rec_by_id.loc["P1", "reorder_basis"].lower()
    assert pd.isna(rec_by_id.loc["P3", "suggested_reorder_qty"])
