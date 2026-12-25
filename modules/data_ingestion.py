"""Universal Data Ingestion Engine for CSV and Excel datasets."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from modules.schema_detection import find_common_join_keys
from utils.helpers import UPLOADS_DIR


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def get_excel_sheet_names(source: Union[str, Path, io.BytesIO]) -> List[str]:
    """List sheet names inside an Excel workbook."""
    excel = pd.ExcelFile(source)
    return list(excel.sheet_names)


def load_dataset(
    source: Union[str, Path, io.BytesIO],
    filename: Optional[str] = None,
    sheet_name: Optional[Union[str, int]] = 0,
    max_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a CSV or Excel dataset from disk or an in-memory upload buffer.

    Returns:
        df: Loaded pandas DataFrame.
        meta: Metadata dict (filename, format, rows, cols, encoding, sheet_name).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        name = filename or path.name
        ext = path.suffix.lower()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
    else:
        name = filename or getattr(source, "name", "uploaded_dataset.csv")
        ext = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    encoding_used = None
    sheet_used = None

    if ext == ".csv":
        # Try utf-8-sig first, fallback to latin-1
        last_err = None
        df = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(
                    source,
                    encoding=enc,
                    low_memory=False,
                    nrows=max_rows,
                )
                encoding_used = enc
                break
            except UnicodeDecodeError as exc:
                last_err = exc
        if df is None:
            raise ValueError(f"Could not decode CSV file '{name}': {last_err}")
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        sheet_used = 0 if sheet_name is None else sheet_name
        df = pd.read_excel(source, sheet_name=sheet_used, nrows=max_rows)

    # Clean whitespace around column headers only (preserve raw values)
    df.columns = [str(c).strip() for c in df.columns]

    meta = {
        "filename": name,
        "format": ext.lstrip("."),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "encoding": encoding_used,
        "sheet_name": sheet_used,
    }
    return df, meta


def save_uploaded_file(uploaded_file: Any, subfolder: Optional[str] = None) -> Path:
    """Persist a Streamlit UploadedFile safely into data/uploads/ without touching root datasets."""
    target_dir = UPLOADS_DIR / subfolder if subfolder else UPLOADS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    dest = target_dir / safe_name
    if hasattr(uploaded_file, "getbuffer"):
        dest.write_bytes(uploaded_file.getbuffer())
    elif hasattr(uploaded_file, "read"):
        uploaded_file.seek(0)
        dest.write_bytes(uploaded_file.read())
    return dest


def merge_datasets(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    join_keys: Optional[List[str]] = None,
    how: str = "left",
    suffixes: Tuple[str, str] = ("", "_inv"),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge two canonicalized datasets on validated common keys.

    Raises ValueError with an explanatory message if datasets are incompatible.
    """
    if left_df is None or left_df.empty:
        raise ValueError("Left dataset is empty; cannot merge.")
    if right_df is None or right_df.empty:
        raise ValueError("Right dataset is empty; cannot merge.")

    available_keys = find_common_join_keys(left_df, right_df)
    compatible_map = {k["column"]: k for k in available_keys if k["compatible"]}

    if not compatible_map:
        left_cols = ", ".join(list(left_df.columns[:8]))
        right_cols = ", ".join(list(right_df.columns[:8]))
        raise ValueError(
            "Incompatible datasets: no common identifier columns with overlapping values were found. "
            f"Left columns include [{left_cols}]; Right columns include [{right_cols}]. "
            "Please map matching identifier columns (e.g., product_id, store_id) before merging."
        )

    if join_keys is None:
        # Prefer product_id + store_id if both are compatible
        preferred = [k for k in ("product_id", "store_id") if k in compatible_map]
        keys_to_use = preferred if preferred else [next(iter(compatible_map.keys()))]
    else:
        missing_in_compat = [k for k in join_keys if k not in compatible_map]
        if missing_in_compat:
            raise ValueError(
                f"Selected join key(s) {missing_in_compat} are missing or have zero overlapping values. "
                f"Compatible keys: {list(compatible_map.keys())}"
            )
        keys_to_use = list(join_keys)

    # Normalize join keys as stripped strings on copies to prevent silent int/str mismatches
    l_copy = left_df.copy()
    r_copy = right_df.copy()
    for k in keys_to_use:
        l_copy[k] = l_copy[k].astype(str).str.strip()
        r_copy[k] = r_copy[k].astype(str).str.strip()

    # Drop duplicate non-key rows if right table is not unique on join keys? No — report cardinality!
    right_dups = int(r_copy.duplicated(subset=keys_to_use).sum())
    merged = pd.merge(l_copy, r_copy, on=keys_to_use, how=how, suffixes=suffixes)

    report = {
        "join_keys": keys_to_use,
        "how": how,
        "left_rows": int(len(left_df)),
        "right_rows": int(len(right_df)),
        "right_duplicate_keys": right_dups,
        "merged_rows": int(len(merged)),
        "key_overlap": [compatible_map[k] for k in keys_to_use],
    }
    return merged, report
