"""Data Validation & Quality Report Generator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.helpers import infer_column_type, safe_parse_datetime


def generate_quality_report(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    required_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive data quality report without modifying the input DataFrame."""
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    exact_duplicates = int(df.duplicated().sum()) if total_rows > 0 else 0
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2)

    column_profiles: List[Dict[str, Any]] = []
    warnings: List[Dict[str, str]] = []  # {"level": "error"|"warning"|"info", "message": ...}

    if total_rows == 0:
        warnings.append({"level": "error", "message": f"{dataset_name} contains 0 rows."})

    if exact_duplicates > 0:
        pct = exact_duplicates / max(total_rows, 1) * 100
        warnings.append({
            "level": "warning",
            "message": f"Detected {exact_duplicates:,} exact duplicate row(s) ({pct:.2f}%).",
        })

    if required_columns:
        missing_req = [c for c in required_columns if c not in df.columns]
        if missing_req:
            warnings.append({
                "level": "error",
                "message": f"Missing required canonical column(s): {', '.join(missing_req)}.",
            })

    total_missing_cells = 0
    for col in df.columns:
        s = df[col]
        miss_count = int(s.isna().sum())
        total_missing_cells += miss_count
        miss_pct = round(miss_count / max(total_rows, 1) * 100.0, 2)
        inferred = infer_column_type(s)
        non_null = s.dropna()
        n_unique = int(non_null.nunique()) if not non_null.empty else 0

        profile: Dict[str, Any] = {
            "column": col,
            "inferred_type": inferred,
            "missing_count": miss_count,
            "missing_pct": miss_pct,
            "unique_count": n_unique,
            "min": None,
            "max": None,
            "negative_count": 0,
            "zero_count": 0,
            "sentinel_future_dates": 0,
            "sample_values": ", ".join(non_null.astype(str).unique()[:3].tolist()) if not non_null.empty else "",
        }

        if miss_pct == 100.0:
            warnings.append({
                "level": "warning",
                "message": f"Column '{col}' is 100% missing (empty).",
            })
        elif miss_pct >= 20.0:
            warnings.append({
                "level": "warning",
                "message": f"Column '{col}' has {miss_pct:.1f}% missing values ({miss_count:,} rows).",
            })

        if n_unique == 1 and total_rows > 1:
            warnings.append({
                "level": "info",
                "message": f"Column '{col}' is constant (only 1 unique value: '{profile['sample_values']}').",
            })

        if inferred in ("integer", "float", "boolean_numeric"):
            num = pd.to_numeric(non_null, errors="coerce").dropna()
            if not num.empty:
                profile["min"] = round(float(num.min()), 4)
                profile["max"] = round(float(num.max()), 4)
                profile["negative_count"] = int((num < 0).sum())
                profile["zero_count"] = int((num == 0).sum())
                if profile["negative_count"] > 0:
                    warnings.append({
                        "level": "info",
                        "message": (
                            f"Column '{col}' contains {profile['negative_count']:,} negative value(s) "
                            f"(min={profile['min']}). Verify if these are returns/adjustments."
                        ),
                    })
        elif inferred in ("datetime", "date_string"):
            parsed, sentinel = safe_parse_datetime(non_null)
            sentinel_cnt = int(sentinel.sum())
            profile["sentinel_future_dates"] = sentinel_cnt
            valid_dates = parsed.dropna()
            if not valid_dates.empty:
                profile["min"] = valid_dates.min().strftime("%Y-%m-%d")
                profile["max"] = valid_dates.max().strftime("%Y-%m-%d")
            if sentinel_cnt > 0:
                warnings.append({
                    "level": "info",
                    "message": (
                        f"Column '{col}' has {sentinel_cnt:,} far-future sentinel date(s) "
                        "(e.g., 9999-12-31), typical of active SCD Type 2 snapshot records."
                    ),
                })

        column_profiles.append(profile)

    total_cells = max(total_rows * total_cols, 1)
    completeness_pct = round((1.0 - total_missing_cells / total_cells) * 100.0, 2)

    # Simple quality score (0-100)
    penalty = 0.0
    penalty += min(30.0, (100.0 - completeness_pct) * 0.8)
    penalty += min(20.0, (exact_duplicates / max(total_rows, 1)) * 100.0)
    if required_columns:
        miss_req_cnt = sum(1 for c in required_columns if c not in df.columns)
        penalty += min(40.0, miss_req_cnt * 20.0)
    quality_score = round(max(0.0, 100.0 - penalty), 1)

    return {
        "dataset_name": dataset_name,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "exact_duplicates": exact_duplicates,
        "memory_mb": memory_mb,
        "completeness_pct": completeness_pct,
        "quality_score": quality_score,
        "column_profiles": column_profiles,
        "warnings": warnings,
    }


def validate_sales_readiness(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate whether a canonicalized sales DataFrame is ready for demand forecasting."""
    issues: List[str] = []
    for col in ("product_id", "date", "quantity"):
        if col not in df.columns:
            issues.append(f"Required column '{col}' is not mapped.")

    if issues:
        return {"ready": False, "issues": issues, "n_products": 0, "n_days": 0}

    parsed_dates, _ = safe_parse_datetime(df["date"])
    valid_dates = parsed_dates.dropna()
    n_days = int(valid_dates.dt.normalize().nunique()) if not valid_dates.empty else 0
    n_products = int(df["product_id"].dropna().nunique())

    if n_days < 14:
        issues.append(f"Insufficient date span: only {n_days} unique day(s) found (need at least 14 days).")
    if n_products == 0:
        issues.append("No valid product IDs found.")

    return {
        "ready": len(issues) == 0,
        "issues": issues,
        "n_products": n_products,
        "n_days": n_days,
        "date_min": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        "date_max": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
    }


def validate_inventory_readiness(df: pd.DataFrame) -> Dict[str, Any]:
    """Check what inventory fields are available vs unavailable (no fabricated values)."""
    issues: List[str] = []
    for col in ("product_id", "stock_qty"):
        if col not in df.columns:
            issues.append(f"Required inventory column '{col}' is not mapped.")

    optional_available = [
        c for c in ("store_id", "lead_time", "reorder_point", "safety_stock", "stockout_label",
                    "unit_selling_price", "unit_cost_price", "stock_value", "stock_cost", "supplier")
        if c in df.columns
    ]
    optional_missing = [
        c for c in ("lead_time", "reorder_point", "safety_stock", "stockout_label")
        if c not in df.columns
    ]

    return {
        "ready": len(issues) == 0,
        "issues": issues,
        "available_optional": optional_available,
        "missing_optional": optional_missing,
        "has_scd2_interval": "snapshot_start_date" in df.columns and "snapshot_end_date" in df.columns,
        "has_stockout_labels": "stockout_label" in df.columns and df["stockout_label"].notna().any(),
    }
