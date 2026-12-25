"""Inventory Analytics Module.

Combines actual product-level sales/demand metrics with actual current inventory
snapshots (when available). Never fabricates missing inventory or supplier fields.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def classify_demand_trend(row: pd.Series) -> str:
    """Classify product demand trajectory transparently."""
    units_30 = float(row.get("units_last_30d", 0.0))
    prior_30 = float(row.get("units_prior_30d", 0.0))
    trend_pct = float(row.get("demand_trend_pct", 0.0))

    if units_30 == 0 and prior_30 == 0:
        return "Inactive / No Recent Sales"
    if prior_30 == 0 and units_30 > 0:
        return "New / Emerging Demand"
    if trend_pct >= 25.0:
        return "Increasing Demand"
    if trend_pct <= -25.0:
        return "Declining Demand"
    return "Stable Demand"


def analyze_inventory(
    portfolio_df: pd.DataFrame,
    inventory_snapshot: Optional[pd.DataFrame] = None,
    product_meta: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Build a unified product-level inventory intelligence table.

    Returns dict with:
        - table: merged DataFrame
        - has_inventory: bool
        - has_lead_time: bool
        - has_stockout_labels: bool
        - unavailable_fields: list of fields not present in source data
        - highlights: dict of DataFrames (increasing, declining, unusually_high, low_sales)
    """
    if portfolio_df is None or portfolio_df.empty:
        return {
            "table": pd.DataFrame(),
            "has_inventory": False,
            "has_lead_time": False,
            "has_stockout_labels": False,
            "unavailable_fields": ["current_stock", "lead_time", "reorder_point", "safety_stock", "stockout_label"],
            "highlights": {},
        }

    df = portfolio_df.copy()
    df["product_id"] = df["product_id"].astype(str).str.strip()

    # Attach descriptive product metadata if available
    if product_meta is not None and not product_meta.empty and "product_id" in product_meta.columns:
        meta = product_meta.copy()
        meta["product_id"] = meta["product_id"].astype(str).str.strip()
        extra_cols = [c for c in meta.columns if c == "product_id" or c not in df.columns]
        df = df.merge(meta[extra_cols], on="product_id", how="left")

    has_inventory = inventory_snapshot is not None and not inventory_snapshot.empty and "current_stock" in inventory_snapshot.columns
    has_lead_time = False
    has_reorder_point = False
    has_safety_stock = False
    unavailable_fields = []

    if has_inventory:
        inv = inventory_snapshot.copy()
        inv["product_id"] = inv["product_id"].astype(str).str.strip()
        inv_cols = [c for c in inv.columns if c == "product_id" or c not in df.columns]
        df = df.merge(inv[inv_cols], on="product_id", how="left")
        has_lead_time = "lead_time" in df.columns and df["lead_time"].notna().any()
        has_reorder_point = "reorder_point" in df.columns and df["reorder_point"].notna().any()
        has_safety_stock = "safety_stock" in df.columns and df["safety_stock"].notna().any()

        # Days of supply (only when inventory & positive forecast exist)
        df["days_of_supply"] = np.where(
            df["current_stock"].notna() & (df["avg_daily_forecast"] > 0),
            np.maximum(0.0, df["current_stock"]) / df["avg_daily_forecast"],
            np.nan,
        ).round(1)

        # Coverage ratio vs 30-day forecasted demand
        df["coverage_ratio_30d"] = np.where(
            df["current_stock"].notna() & (df["forecast_30d"] > 0),
            np.maximum(0.0, df["current_stock"]) / df["forecast_30d"],
            np.nan,
        ).round(2)
    else:
        unavailable_fields.append("current_stock")
        df["days_of_supply"] = np.nan
        df["coverage_ratio_30d"] = np.nan

    if not has_lead_time:
        unavailable_fields.append("lead_time")
    if not has_reorder_point:
        unavailable_fields.append("reorder_point")
    if not has_safety_stock:
        unavailable_fields.append("safety_stock")
    unavailable_fields.append("stockout_label")

    # Demand trend classification
    df["trend_label"] = df.apply(classify_demand_trend, axis=1)

    # Identify unusually high demand (recent 30d velocity >= 2x historical mean and >= 5 units)
    df["unusually_high_demand"] = (
        (df["avg_daily_historical"] > 0)
        & (df["recent_daily_velocity"] >= 2.0 * df["avg_daily_historical"])
        & (df["units_last_30d"] >= 5)
    )

    # Low historical sales (bottom quartile)
    q25 = df["total_units_sold"].quantile(0.25)
    df["low_sales_flag"] = df["total_units_sold"] <= max(q25, 1)

    highlights = {
        "increasing": df.loc[df["trend_label"] == "Increasing Demand"].sort_values("demand_trend_pct", ascending=False),
        "declining": df.loc[df["trend_label"] == "Declining Demand"].sort_values("demand_trend_pct", ascending=True),
        "unusually_high": df.loc[df["unusually_high_demand"]].sort_values("units_last_30d", ascending=False),
        "low_sales": df.loc[df["low_sales_flag"]].sort_values("total_units_sold", ascending=True),
    }

    return {
        "table": df,
        "has_inventory": has_inventory,
        "has_lead_time": has_lead_time,
        "has_reorder_point": has_reorder_point,
        "has_safety_stock": has_safety_stock,
        "has_stockout_labels": False,
        "unavailable_fields": unavailable_fields,
        "highlights": highlights,
    }
