"""Actionable Inventory & Reorder Recommendations Engine."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd


def generate_recommendations(
    risk_table: pd.DataFrame,
    planning_horizon_days: int = 30,
    safety_buffer_pct: float = 15.0,
) -> pd.DataFrame:
    """Generate transparent reorder quantities and inventory actions.

    Does NOT fabricate supplier lead times. If `lead_time` is absent, clearly
    labels the reorder calculation as a horizon-based estimate using the user's
    chosen planning horizon and safety buffer percentage.
    """
    if risk_table is None or risk_table.empty:
        return pd.DataFrame()

    df = risk_table.copy()
    buffer_mult = 1.0 + max(0.0, float(safety_buffer_pct)) / 100.0

    actions = []
    target_stocks = []
    reorder_qtys = []
    calc_bases = []
    priorities = []

    for _, row in df.iterrows():
        stock = row.get("current_stock", np.nan)
        daily_fc = float(row.get("avg_daily_forecast", 0.0) or 0.0)
        lead_time = row.get("lead_time", np.nan)
        risk = str(row.get("risk_level", "Unavailable"))
        trend = str(row.get("trend_label", ""))
        dos = row.get("days_of_supply", np.nan)

        if pd.isna(stock):
            actions.append("Upload inventory data to compute reorder quantity")
            target_stocks.append(np.nan)
            reorder_qtys.append(np.nan)
            calc_bases.append("Unavailable (missing current_stock)")
            priorities.append("Unavailable")
            continue

        stock_val = max(0.0, float(stock))
        if pd.notna(lead_time) and float(lead_time) > 0:
            cover_days = max(float(lead_time), float(planning_horizon_days))
            basis = f"Lead time ({lead_time:.0f}d) / {planning_horizon_days}d horizon + {safety_buffer_pct:.0f}% buffer"
        else:
            cover_days = float(planning_horizon_days)
            basis = f"Horizon estimate ({planning_horizon_days}d + {safety_buffer_pct:.0f}% buffer; no lead time in data)"

        target = math.ceil(daily_fc * cover_days * buffer_mult) if daily_fc > 0 else 0
        reorder = max(0, int(target - stock_val))

        if risk == "High Risk":
            action = f"Urgent Reorder: order {reorder:,} units" if reorder > 0 else "Review negative/zero stock record"
            priority = "P1 - Urgent"
        elif risk == "Medium Risk":
            action = f"Reorder Soon: plan {reorder:,} units" if reorder > 0 else "Monitor stock closely"
            priority = "P2 - High"
        elif pd.notna(dos) and float(dos) > 180 and trend == "Declining Demand":
            action = "Overstock / Declining: consider markdown or pause replenishment"
            priority = "P3 - Optimize"
        elif trend == "Increasing Demand" and reorder > 0:
            action = f"Growing Demand: top up {reorder:,} units"
            priority = "P2 - High"
        else:
            action = "Healthy: maintain current stock"
            priority = "P4 - Monitor"

        actions.append(action)
        target_stocks.append(target)
        reorder_qtys.append(reorder)
        calc_bases.append(basis)
        priorities.append(priority)

    df["target_stock_level"] = target_stocks
    df["suggested_reorder_qty"] = reorder_qtys
    df["reorder_basis"] = calc_bases
    df["recommended_action"] = actions
    df["priority"] = priorities

    # Estimated reorder cost only if actual unit_cost_price exists
    if "unit_cost_price" in df.columns:
        df["est_reorder_cost"] = np.where(
            df["suggested_reorder_qty"].notna() & df["unit_cost_price"].notna() & (df["unit_cost_price"] > 0),
            df["suggested_reorder_qty"] * df["unit_cost_price"],
            np.nan,
        ).round(2)

    return df


def summarize_portfolio_kpis(rec_df: pd.DataFrame, sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute top-level KPI metrics strictly from actual processed data."""
    total_products = int(rec_df["product_id"].nunique()) if not rec_df.empty else 0
    total_hist_sales = float(sales_df["quantity"].sum()) if sales_df is not None and not sales_df.empty else 0.0
    total_revenue = (
        float(sales_df["revenue"].sum())
        if sales_df is not None and not sales_df.empty and "revenue" in sales_df.columns
        else None
    )
    fc_7 = float(rec_df["forecast_7d"].sum()) if "forecast_7d" in rec_df.columns else 0.0
    fc_15 = float(rec_df["forecast_15d"].sum()) if "forecast_15d" in rec_df.columns else 0.0
    fc_30 = float(rec_df["forecast_30d"].sum()) if "forecast_30d" in rec_df.columns else 0.0

    high_risk = int((rec_df["risk_level"] == "High Risk").sum()) if "risk_level" in rec_df.columns else 0
    med_risk = int((rec_df["risk_level"] == "Medium Risk").sum()) if "risk_level" in rec_df.columns else 0
    low_risk = int((rec_df["risk_level"] == "Low Risk").sum()) if "risk_level" in rec_df.columns else 0
    attention = high_risk + med_risk

    total_stock = (
        float(rec_df["current_stock"].sum())
        if "current_stock" in rec_df.columns and rec_df["current_stock"].notna().any()
        else None
    )
    total_reorder = (
        float(rec_df["suggested_reorder_qty"].sum())
        if "suggested_reorder_qty" in rec_df.columns and rec_df["suggested_reorder_qty"].notna().any()
        else None
    )

    return {
        "total_products": total_products,
        "total_hist_sales": total_hist_sales,
        "total_revenue": total_revenue,
        "forecast_7d": fc_7,
        "forecast_15d": fc_15,
        "forecast_30d": fc_30,
        "high_risk_count": high_risk,
        "medium_risk_count": med_risk,
        "low_risk_count": low_risk,
        "attention_count": attention,
        "total_current_stock": total_stock,
        "total_suggested_reorder": total_reorder,
    }
