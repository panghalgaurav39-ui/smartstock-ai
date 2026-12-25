"""Transparent Rule-Based Stockout Risk Engine.

Because retail sales/inventory exports rarely include genuine ground-truth stockout
labels, this module uses explicit, auditable business rules rather than claiming
to be a supervised ML classifier.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def _evaluate_row(
    row: pd.Series,
    high_risk_days: float = 10.0,
    medium_risk_days: float = 21.0,
) -> Tuple[str, float, str]:
    """Return (risk_level, risk_score_0_100, human_readable_reasons)."""
    stock = row.get("current_stock", np.nan)
    forecast_30d = float(row.get("forecast_30d", 0.0) or 0.0)
    daily_fc = float(row.get("avg_daily_forecast", 0.0) or 0.0)
    trend_pct = float(row.get("demand_trend_pct", 0.0) or 0.0)
    lead_time = row.get("lead_time", np.nan)
    has_lead_time = pd.notna(lead_time) and float(lead_time) > 0

    if pd.isna(stock):
        return (
            "Unavailable",
            np.nan,
            "Current inventory quantity is missing for this product; stockout risk cannot be calculated.",
        )

    stock_val = float(stock)
    reasons: List[str] = []
    score = 0.0

    # Zero / negative stock is highest risk if there is any active demand
    if stock_val <= 0:
        if forecast_30d > 0 or daily_fc > 0:
            score = 95.0
            reasons.append(f"Current stock is {stock_val:.0f} unit(s) while 30-day forecasted demand is {forecast_30d:.1f} units.")
            return "High Risk", score, " | ".join(reasons)
        return "Low Risk", 10.0, "Zero/negative stock, but zero forecasted demand."

    # Active stock with zero forecasted demand
    if daily_fc <= 0:
        return "Low Risk", 5.0, f"{stock_val:.0f} unit(s) on hand with minimal/zero forecasted demand."

    dos = stock_val / daily_fc
    high_thresh = float(lead_time) if has_lead_time else high_risk_days
    med_thresh = float(lead_time) * 1.8 if has_lead_time else medium_risk_days

    if dos <= high_thresh:
        score += 65.0
        basis = f"supplier lead time ({lead_time:.0f}d)" if has_lead_time else f"{high_risk_days:.0f}-day high-risk threshold"
        reasons.append(f"Estimated {dos:.1f} days of supply is at or below {basis}.")
    elif dos <= med_thresh:
        score += 38.0
        basis = f"1.8x lead time ({med_thresh:.0f}d)" if has_lead_time else f"{medium_risk_days:.0f}-day buffer threshold"
        reasons.append(f"Estimated {dos:.1f} days of supply is below {basis}.")
    else:
        score += 10.0
        reasons.append(f"Healthy coverage: {dos:.1f} days of supply on hand.")

    # Demand acceleration factor
    if trend_pct >= 25.0:
        score += 20.0
        reasons.append(f"Demand accelerating (+{trend_pct:.1f}% vs prior 30 days).")
    elif trend_pct >= 10.0:
        score += 8.0
        reasons.append(f"Demand moderately growing (+{trend_pct:.1f}%).")
    elif trend_pct <= -25.0:
        score = max(5.0, score - 10.0)
        reasons.append(f"Demand declining ({trend_pct:.1f}% vs prior 30 days).")

    # Store-level depletion check if available
    neg_locs = row.get("negative_stock_locations", 0)
    zero_locs = row.get("zero_stock_locations", 0)
    if pd.notna(neg_locs) and float(neg_locs) > 0:
        score += 10.0
        reasons.append(f"{int(neg_locs)} location(s) show negative stock balances.")
    elif pd.notna(zero_locs) and float(zero_locs) >= 3:
        score += 5.0
        reasons.append(f"{int(zero_locs)} location(s) are already at zero stock.")

    score = round(min(100.0, max(0.0, score)), 1)
    if score >= 65.0:
        level = "High Risk"
    elif score >= 35.0:
        level = "Medium Risk"
    else:
        level = "Low Risk"

    return level, score, " | ".join(reasons)


def assess_stockout_risk(
    inventory_table: pd.DataFrame,
    high_risk_days: float = 10.0,
    medium_risk_days: float = 21.0,
) -> pd.DataFrame:
    """Attach rule-based stockout risk levels, scores, and explanations."""
    if inventory_table is None or inventory_table.empty:
        return pd.DataFrame()

    df = inventory_table.copy()
    results = df.apply(
        lambda r: _evaluate_row(r, high_risk_days=high_risk_days, medium_risk_days=medium_risk_days),
        axis=1,
    )
    df["risk_level"] = [r[0] for r in results]
    df["risk_score"] = [r[1] for r in results]
    df["risk_reasons"] = [r[2] for r in results]
    df["risk_methodology"] = "Rule-based (no ground-truth stockout labels in dataset)"
    return df
