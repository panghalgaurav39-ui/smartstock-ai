"""Data Preprocessing Pipeline for Sales and Inventory Datasets."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.helpers import is_sentinel_future_date_series, safe_parse_datetime


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Return boolean mask flagging outliers using the IQR rule."""
    clean = pd.to_numeric(series, errors="coerce")
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=series.index)
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (clean < lower) | (clean > upper)


def extract_product_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract unique product-level descriptive attributes from available canonical columns."""
    meta_cols = [
        c for c in ("product_id", "product_name", "division", "category", "subcategory", "segment", "supplier")
        if c in df.columns
    ]
    if "product_id" not in meta_cols:
        return pd.DataFrame()
    sub = df[meta_cols].copy()
    sub["product_id"] = sub["product_id"].astype(str).str.strip()
    # Keep first non-null attribute per product
    return sub.groupby("product_id", as_index=False).first()


def preprocess_sales(
    df: pd.DataFrame,
    return_mode: str = "gross_only",
    remove_duplicates: bool = True,
    drop_empty_cols: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean a canonicalized sales DataFrame for demand forecasting and analytics.

    Args:
        df: Canonicalized sales DataFrame (must contain product_id, date, quantity).
        return_mode:
            - "gross_only": exclude return rows / negative quantities so demand reflects units ordered.
            - "net": keep return rows so demand reflects net units (sales minus returns).
        remove_duplicates: drop exact duplicate rows.
        drop_empty_cols: drop columns that are 100% NaN.

    Returns:
        cleaned_df: Cleaned transactional sales DataFrame.
        log: Summary dict of every preprocessing step applied.
    """
    log: Dict[str, Any] = {
        "input_rows": int(len(df)),
        "return_mode": return_mode,
        "dropped_empty_columns": [],
        "duplicates_removed": 0,
        "invalid_dates_removed": 0,
        "invalid_qty_removed": 0,
        "returns_excluded": 0,
        "outliers_flagged": 0,
    }

    work = df.copy()

    if drop_empty_cols:
        empty_cols = [c for c in work.columns if work[c].isna().all()]
        if empty_cols:
            work = work.drop(columns=empty_cols)
            log["dropped_empty_columns"] = empty_cols

    if remove_duplicates:
        before = len(work)
        work = work.drop_duplicates()
        log["duplicates_removed"] = int(before - len(work))

    for req in ("product_id", "date", "quantity"):
        if req not in work.columns:
            raise ValueError(f"Required canonical column '{req}' missing from sales dataset.")

    # Normalize IDs
    work["product_id"] = work["product_id"].astype(str).str.strip()
    if "store_id" in work.columns:
        work["store_id"] = work["store_id"].astype(str).str.strip()

    # Parse dates safely
    parsed_date, sentinel = safe_parse_datetime(work["date"])
    work["date"] = parsed_date.dt.normalize()
    bad_dates = work["date"].isna() | sentinel
    log["invalid_dates_removed"] = int(bad_dates.sum())
    work = work.loc[~bad_dates].copy()

    # Convert numeric columns
    num_cols = [c for c in ("quantity", "revenue", "cost", "unit_price", "transactions") if c in work.columns]
    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    bad_qty = work["quantity"].isna()
    log["invalid_qty_removed"] = int(bad_qty.sum())
    work = work.loc[~bad_qty].copy()

    # Handle returns explicitly
    if "is_return" in work.columns:
        ret_numeric = pd.to_numeric(work["is_return"], errors="coerce")
        if ret_numeric.notna().any():
            is_ret_mask = ret_numeric.fillna(0) != 0
        else:
            is_ret_mask = work["is_return"].astype(str).str.lower().isin({"true", "yes", "y", "1", "return"})
    else:
        is_ret_mask = work["quantity"] < 0

    work["_is_return_flag"] = is_ret_mask | (work["quantity"] < 0)

    if return_mode == "gross_only":
        ret_count = int(work["_is_return_flag"].sum())
        work = work.loc[~work["_is_return_flag"]].copy()
        log["returns_excluded"] = ret_count
    else:
        log["returns_excluded"] = 0

    # Derive unit_price if absent but revenue & quantity exist
    if "unit_price" not in work.columns and "revenue" in work.columns:
        valid = work["quantity"].abs() > 0
        work["unit_price"] = np.nan
        work.loc[valid, "unit_price"] = (work.loc[valid, "revenue"] / work.loc[valid, "quantity"]).round(4)

    # Flag outliers (do NOT silently delete real spikes)
    work["is_outlier"] = detect_outliers_iqr(work["quantity"], multiplier=2.5)
    log["outliers_flagged"] = int(work["is_outlier"].sum())

    # Fill missing optional numeric columns with median? Leave NaN unless zero-safe count
    if "transactions" in work.columns:
        work["transactions"] = work["transactions"].fillna(0)

    work = work.sort_values("date").reset_index(drop=True)
    log["output_rows"] = int(len(work))
    log["date_min"] = work["date"].min().strftime("%Y-%m-%d") if not work.empty else None
    log["date_max"] = work["date"].max().strftime("%Y-%m-%d") if not work.empty else None
    log["n_products"] = int(work["product_id"].nunique()) if not work.empty else 0
    return work, log


def aggregate_daily_demand(
    sales_df: pd.DataFrame,
    product_id: Optional[str] = None,
    fill_missing_days: bool = True,
) -> pd.DataFrame:
    """Aggregate transactional sales into a continuous daily demand series.

    If product_id is None, aggregates across all products (total portfolio demand).
    Otherwise aggregates for the selected product_id.
    """
    df = sales_df
    if product_id is not None:
        df = df.loc[df["product_id"] == str(product_id).strip()]
    if df.empty:
        return pd.DataFrame(columns=["date", "quantity"])

    agg_dict: Dict[str, str] = {"quantity": "sum"}
    if "revenue" in df.columns:
        agg_dict["revenue"] = "sum"
    if "cost" in df.columns:
        agg_dict["cost"] = "sum"
    if "transactions" in df.columns:
        agg_dict["transactions"] = "sum"
    if "unit_price" in df.columns:
        agg_dict["unit_price"] = "mean"

    daily = df.groupby("date", as_index=False).agg(agg_dict).sort_values("date")

    if fill_missing_days and len(daily) > 1:
        full_range = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
        daily = daily.set_index("date").reindex(full_range)
        daily.index.name = "date"
        daily["quantity"] = daily["quantity"].fillna(0.0)
        for col in ("revenue", "cost", "transactions"):
            if col in daily.columns:
                daily[col] = daily[col].fillna(0.0)
        if "unit_price" in daily.columns:
            daily["unit_price"] = daily["unit_price"].ffill().bfill()
        daily = daily.reset_index()

    return daily


def build_product_daily_panel(
    sales_df: pd.DataFrame,
    top_n_products: Optional[int] = None,
    min_active_days: int = 1,
) -> pd.DataFrame:
    """Aggregate sales to (product_id, date) panel for multi-product analysis."""
    agg_dict: Dict[str, str] = {"quantity": "sum"}
    if "revenue" in sales_df.columns:
        agg_dict["revenue"] = "sum"
    panel = sales_df.groupby(["product_id", "date"], as_index=False).agg(agg_dict)

    if min_active_days > 1:
        counts = panel.groupby("product_id")["date"].nunique()
        keep = counts[counts >= min_active_days].index
        panel = panel.loc[panel["product_id"].isin(keep)]

    if top_n_products is not None:
        top_ids = (
            panel.groupby("product_id")["quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(top_n_products)
            .index
        )
        panel = panel.loc[panel["product_id"].isin(top_ids)]

    return panel.sort_values(["product_id", "date"]).reset_index(drop=True)


def preprocess_inventory(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean a canonicalized inventory DataFrame and extract the current active snapshot.

    Automatically handles SCD Type 2 interval tables (snapshot_start_date / snapshot_end_date)
    so historical snapshots are never double-counted as current stock.

    Returns:
        product_snapshot: One row per product_id with aggregated current stock & available metrics.
        active_detail: Row-level active snapshot (e.g., per product_id x store_id).
        log: Summary dict of preprocessing actions.
    """
    log: Dict[str, Any] = {
        "input_rows": int(len(df)),
        "duplicates_removed": 0,
        "snapshot_strategy": "full_table",
        "active_rows": 0,
        "has_negative_stock": False,
        "negative_stock_rows": 0,
        "n_products": 0,
    }

    work = df.copy()
    if "product_id" not in work.columns or "stock_qty" not in work.columns:
        raise ValueError("Inventory dataset must have mapped 'product_id' and 'stock_qty' columns.")

    if remove_duplicates:
        before = len(work)
        work = work.drop_duplicates()
        log["duplicates_removed"] = int(before - len(work))

    work["product_id"] = work["product_id"].astype(str).str.strip()
    if "store_id" in work.columns:
        work["store_id"] = work["store_id"].astype(str).str.strip()

    num_cols = [
        c for c in ("stock_qty", "stock_value", "stock_cost", "unit_selling_price", "unit_cost_price",
                    "lead_time", "reorder_point", "safety_stock")
        if c in work.columns
    ]
    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    key_cols = ["product_id", "store_id"] if "store_id" in work.columns else ["product_id"]

    # Detect active current snapshot without double-counting SCD2 history
    if "snapshot_end_date" in work.columns:
        sentinel_active = is_sentinel_future_date_series(work["snapshot_end_date"])
        if sentinel_active.any():
            active = work.loc[sentinel_active].copy()
            log["snapshot_strategy"] = "scd2_sentinel_end_date"
        else:
            parsed_end, _ = safe_parse_datetime(work["snapshot_end_date"])
            work["_parsed_end"] = parsed_end
            active = work.sort_values("_parsed_end").groupby(key_cols, as_index=False).tail(1).drop(columns=["_parsed_end"])
            log["snapshot_strategy"] = "latest_end_date_per_key"
    elif "snapshot_date" in work.columns:
        parsed_snap, _ = safe_parse_datetime(work["snapshot_date"])
        work["_parsed_snap"] = parsed_snap
        active = work.sort_values("_parsed_snap").groupby(key_cols, as_index=False).tail(1).drop(columns=["_parsed_snap"])
        log["snapshot_strategy"] = "latest_snapshot_date_per_key"
    elif "snapshot_start_date" in work.columns:
        parsed_start, _ = safe_parse_datetime(work["snapshot_start_date"])
        work["_parsed_start"] = parsed_start
        active = work.sort_values("_parsed_start").groupby(key_cols, as_index=False).tail(1).drop(columns=["_parsed_start"])
        log["snapshot_strategy"] = "latest_start_date_per_key"
    else:
        active = work.copy()
        log["snapshot_strategy"] = "as_provided"

    # Also ensure uniqueness on key_cols if multiple active rows still exist
    if "snapshot_start_date" in active.columns and active.duplicated(subset=key_cols).any():
        parsed_start, _ = safe_parse_datetime(active["snapshot_start_date"])
        active["_parsed_start"] = parsed_start
        active = active.sort_values("_parsed_start").groupby(key_cols, as_index=False).tail(1).drop(columns=["_parsed_start"])

    active = active.reset_index(drop=True)
    neg_mask = active["stock_qty"].fillna(0) < 0
    log["has_negative_stock"] = bool(neg_mask.any())
    log["negative_stock_rows"] = int(neg_mask.sum())
    log["active_rows"] = int(len(active))

    # Aggregate to product-level snapshot (do NOT fabricate missing columns!)
    active["_is_zero_stock"] = (active["stock_qty"].fillna(0) == 0).astype(int)
    active["_is_neg_stock"] = (active["stock_qty"].fillna(0) < 0).astype(int)

    agg_spec: Dict[str, Tuple[str, str]] = {
        "current_stock": ("stock_qty", "sum"),
        "zero_stock_locations": ("_is_zero_stock", "sum"),
        "negative_stock_locations": ("_is_neg_stock", "sum"),
    }
    if "store_id" in active.columns:
        agg_spec["active_stores"] = ("store_id", "nunique")
    if "stock_value" in active.columns:
        agg_spec["stock_value"] = ("stock_value", "sum")
    if "stock_cost" in active.columns:
        agg_spec["stock_cost"] = ("stock_cost", "sum")
    if "unit_selling_price" in active.columns:
        agg_spec["unit_selling_price"] = ("unit_selling_price", "mean")
    if "unit_cost_price" in active.columns:
        agg_spec["unit_cost_price"] = ("unit_cost_price", "mean")
    if "lead_time" in active.columns:
        agg_spec["lead_time"] = ("lead_time", "median")
    if "reorder_point" in active.columns:
        agg_spec["reorder_point"] = ("reorder_point", "sum")
    if "safety_stock" in active.columns:
        agg_spec["safety_stock"] = ("safety_stock", "sum")
    if "stock_status" in active.columns:
        agg_spec["stock_status"] = ("stock_status", lambda s: s.mode().iloc[0] if not s.mode().empty else None)

    product_snapshot = active.groupby("product_id", as_index=False).agg(**agg_spec)
    product_snapshot = product_snapshot.sort_values("product_id").reset_index(drop=True)

    # Drop internal helper cols from active_detail
    active_detail = active.drop(columns=["_is_zero_stock", "_is_neg_stock"], errors="ignore")
    log["n_products"] = int(product_snapshot["product_id"].nunique())
    return product_snapshot, active_detail, log
