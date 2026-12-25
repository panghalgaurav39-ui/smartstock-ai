"""Unit tests for the Universal Data Integration Engine (ingestion, schema detection, merging)."""

import pandas as pd
import pytest

from modules.data_ingestion import load_dataset, merge_datasets
from modules.data_validation import generate_quality_report
from modules.schema_detection import apply_column_mapping, detect_schema, find_common_join_keys


def test_schema_detection_grocery_synonyms():
    """Verify different company column names map cleanly without hardcoding."""
    df = pd.DataFrame({
        "order_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "sku": ["SKU-1", "SKU-2", "SKU-1"],
        "units_sold": [10, 5, 8],
        "unit_price": [4.5, 9.0, 4.5],
        "branch_id": ["B1", "B2", "B1"],
    })
    res = detect_schema(df)
    assert res["dataset_role"]["role"] == "sales"
    suggested = res["suggested_mapping"]
    assert suggested["date"] == "order_date"
    assert suggested["product_id"] == "sku"
    assert suggested["quantity"] == "units_sold"
    assert suggested["unit_price"] == "unit_price"
    assert suggested["store_id"] == "branch_id"


def test_schema_detection_flags_ambiguous_columns():
    """Verify unknown/ambiguous columns are not silently forced into wrong roles."""
    df = pd.DataFrame({
        "mystery_metric_x": [1, 2, 3, 4],
        "foo_bar_baz": ["a", "b", "c", "d"],
    })
    res = detect_schema(df)
    assert res["auto_mapping"] == {}
    assert res["dataset_role"]["role"] == "unknown"


def test_apply_mapping_and_merge_compatible():
    sales = pd.DataFrame({
        "item_id": ["P1", "P2"],
        "order_date": ["2026-01-01", "2026-01-02"],
        "qty_sold": [3, 7],
    })
    inv = pd.DataFrame({
        "sku": ["P1", "P2"],
        "on_hand": [20, 5],
    })
    s_mapped = apply_column_mapping(sales, {"product_id": "item_id", "date": "order_date", "quantity": "qty_sold"})
    i_mapped = apply_column_mapping(inv, {"product_id": "sku", "stock_qty": "on_hand"})

    keys = find_common_join_keys(s_mapped, i_mapped)
    assert any(k["column"] == "product_id" and k["common_unique"] == 2 for k in keys)

    merged, report = merge_datasets(s_mapped, i_mapped, join_keys=["product_id"])
    assert len(merged) == 2
    assert "stock_qty" in merged.columns
    assert report["join_keys"] == ["product_id"]


def test_merge_incompatible_raises_clear_error():
    left = pd.DataFrame({"product_id": ["A", "B"], "quantity": [1, 2]})
    right = pd.DataFrame({"product_id": ["X", "Y"], "stock_qty": [10, 20]})
    with pytest.raises(ValueError, match="Incompatible datasets"):
        merge_datasets(left, right)


def test_quality_report_detects_missing_and_duplicates():
    df = pd.DataFrame({
        "a": [1, 1, 2],
        "b": [None, None, None],
        "c": ["2026-01-01", "2026-01-01", "9999-12-31"],
    })
    report = generate_quality_report(df, dataset_name="Test")
    assert report["exact_duplicates"] == 1
    assert any("100% missing" in w["message"] for w in report["warnings"])
    assert any("sentinel" in w["message"].lower() for w in report["warnings"])


def test_load_unsupported_extension(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(bad)
