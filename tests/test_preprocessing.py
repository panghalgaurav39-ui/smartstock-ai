"""Unit tests for preprocessing and leak-free feature engineering."""

import numpy as np
import pandas as pd

from modules.data_preprocessing import (
    aggregate_daily_demand,
    preprocess_inventory,
    preprocess_sales,
)
from modules.feature_engineering import build_single_series_features


def test_preprocess_sales_handles_returns_and_empty_cols():
    raw = pd.DataFrame({
        "product_id": ["P1", "P1", "P1", "P2"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-02", "bad-date"],
        "quantity": [5, -1, 3, 2],
        "is_return": [0, 1, 0, 0],
        "revenue": [50, -10, 30, 20],
        "return_reason": [None, None, None, None],
    })
    clean_gross, log = preprocess_sales(raw, return_mode="gross_only")
    assert "return_reason" in log["dropped_empty_columns"]
    assert log["invalid_dates_removed"] == 1
    assert log["returns_excluded"] == 1
    assert (clean_gross["quantity"] >= 0).all()
    assert len(clean_gross) == 2

    clean_net, _ = preprocess_sales(raw, return_mode="net")
    assert len(clean_net) == 3
    assert clean_net["quantity"].sum() == 7


def test_preprocess_inventory_deduplicates_scd2():
    raw = pd.DataFrame({
        "product_id": ["P1", "P1", "P2"],
        "store_id": ["S1", "S1", "S1"],
        "snapshot_start_date": ["2025-10-01", "2026-01-01", "2026-01-01"],
        "snapshot_end_date": ["2025-12-31", "9999-12-31", "9999-12-31"],
        "stock_qty": [100, 12, 0],
    })
    product_snap, active_detail, log = preprocess_inventory(raw)
    assert log["snapshot_strategy"] == "scd2_sentinel_end_date"
    assert len(active_detail) == 2
    p1_stock = product_snap.loc[product_snap["product_id"] == "P1", "current_stock"].iloc[0]
    assert p1_stock == 12  # Must NOT sum historical 100 + active 12


def test_aggregate_daily_demand_fills_gaps():
    df = pd.DataFrame({
        "product_id": ["P1", "P1"],
        "date": pd.to_datetime(["2026-01-01", "2026-01-05"]),
        "quantity": [4.0, 2.0],
    })
    daily = aggregate_daily_demand(df, product_id="P1", fill_missing_days=True)
    assert len(daily) == 5
    assert daily["quantity"].tolist() == [4.0, 0.0, 0.0, 0.0, 2.0]


def test_features_have_no_target_leakage():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    # Put a giant spike at day 50 and verify day 50's lag/rolling features don't see it
    qty = np.ones(60) * 5.0
    qty[50] = 9999.0
    daily = pd.DataFrame({"date": dates, "quantity": qty})

    feat_df, feat_cols = build_single_series_features(daily)
    row_50 = feat_df.iloc[50]
    assert row_50["lag_1"] == 5.0
    assert row_50["rolling_mean_7"] == 5.0
    # Day 51 SHOULD see the spike in lag_1
    row_51 = feat_df.iloc[51]
    assert row_51["lag_1"] == 9999.0
