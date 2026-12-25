"""Shared utilities, path constants, formatting, and safe parsing helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"

for _d in (UPLOADS_DIR, PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def normalize_col_name(name: str) -> str:
    """Normalize a column name for fuzzy/synonym comparison."""
    s = str(name).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def tokenize_col_name(name: str) -> List[str]:
    """Split a normalized column name into meaningful tokens."""
    norm = normalize_col_name(name)
    if not norm:
        return []
    return [tok for tok in norm.split("_") if tok]


def is_sentinel_future_date_series(series: pd.Series) -> pd.Series:
    """Identify string dates representing far-future active SCD2 markers (e.g. 9999-12-31)."""
    s = series.astype(str).str.strip()
    years = s.str.extract(r"^(\d{4})[-/]", expand=False)
    year_num = pd.to_numeric(years, errors="coerce")
    return year_num >= 2200


def safe_parse_datetime(series: pd.Series, dayfirst: bool = False) -> Tuple[pd.Series, pd.Series]:
    """Safely parse dates into pandas datetime64[ns] while flagging sentinel future dates.

    Returns:
        parsed_dates: Series of datetime64[ns] (sentinel/invalid become NaT).
        sentinel_mask: Boolean Series indicating rows with far-future sentinel dates (year >= 2200).
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, pd.Series(False, index=series.index)

    sentinel_mask = is_sentinel_future_date_series(series)
    cleaned = series.copy()
    cleaned = cleaned.where(~sentinel_mask, np.nan)
    parsed = pd.to_datetime(cleaned, errors="coerce", dayfirst=dayfirst)
    return parsed, sentinel_mask


def infer_column_type(series: pd.Series) -> str:
    """Infer a human-readable semantic type for a pandas Series."""
    non_null = series.dropna()
    if non_null.empty:
        return "empty"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        uniq = non_null.nunique()
        if uniq <= 2 and set(non_null.unique()).issubset({0, 1, 0.0, 1.0}):
            return "boolean_numeric"
        if pd.api.types.is_integer_dtype(series):
            return "integer"
        return "float"

    # Object / string inspection on a sample for speed on large datasets
    sample = non_null.astype(str).str.strip()
    if len(sample) > 500:
        sample = sample.sample(500, random_state=42)

    # Check numeric parseability
    num_parsed = pd.to_numeric(sample.str.replace(",", "", regex=False), errors="coerce")
    if num_parsed.notna().mean() >= 0.9:
        return "numeric_string"

    # Check date parseability (avoid treating pure short numbers as dates)
    date_pattern = sample.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")
    if date_pattern.mean() >= 0.7:
        parsed, sentinel = safe_parse_datetime(sample)
        if (parsed.notna() | sentinel).mean() >= 0.85:
            return "date_string"

    uniq_ratio = non_null.nunique() / max(len(non_null), 1)
    if non_null.nunique() <= 50 or uniq_ratio < 0.05:
        return "categorical"
    return "text_or_id"


def format_number(value: Any, decimals: int = 0) -> str:
    """Format a numeric value safely for UI metrics."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    try:
        v = float(value)
        if decimals == 0:
            return f"{v:,.0f}"
        return f"{v:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_currency(value: Any, symbol: str = "$", decimals: int = 0) -> str:
    """Format a monetary value safely."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    try:
        v = float(value)
        sign = "-" if v < 0 else ""
        return f"{sign}{symbol}{abs(v):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_pct(value: Any, decimals: int = 1) -> str:
    """Format a percentage value (expects 0-100 scale or returns N/A)."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    try:
        return f"{float(value):,.{decimals}f}%"
    except (TypeError, ValueError):
        return str(value)


def save_metadata_json(name: str, payload: Dict[str, Any]) -> Path:
    """Persist metadata JSON in data/processed/."""
    path = PROCESSED_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def load_metadata_json(name: str) -> Optional[Dict[str, Any]]:
    """Load metadata JSON from data/processed/ if present."""
    path = PROCESSED_DIR / name
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_local_datasets(search_dir: Optional[Path] = None) -> List[Path]:
    """Find CSV and Excel files in the project root and data/uploads/ without modifying them."""
    roots = [search_dir] if search_dir else [PROJECT_ROOT, UPLOADS_DIR]
    exts = {".csv", ".xlsx", ".xls"}
    found: List[Path] = []
    seen = set()
    for root in roots:
        if not root or not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."):
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(p)
    return found
