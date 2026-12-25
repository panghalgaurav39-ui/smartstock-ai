"""Universal Schema Detection & Intelligent Column Matching Engine.

Matches arbitrary company column names to canonical SmartStock AI roles using:
1. Exact normalized match
2. Curated synonym matching
3. Token overlap + fuzzy string similarity
4. Data-type sanity checks

Low-confidence mappings are explicitly flagged for user confirmation instead of
being silently applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.helpers import infer_column_type, normalize_col_name, tokenize_col_name

AUTO_CONFIDENCE_THRESHOLD = 0.85
SUGGEST_CONFIDENCE_THRESHOLD = 0.50


@dataclass
class CanonicalField:
    name: str
    label: str
    expected_types: Tuple[str, ...]
    domain: str  # "common", "sales", "inventory"
    synonyms: Tuple[str, ...]
    required_for: Tuple[str, ...] = field(default_factory=tuple)


CANONICAL_FIELDS: Dict[str, CanonicalField] = {
    # Common / Identifier roles
    "product_id": CanonicalField(
        name="product_id",
        label="Product ID / SKU",
        expected_types=("text_or_id", "categorical", "integer", "numeric_string"),
        domain="common",
        synonyms=(
            "product_id", "product_no", "product_number", "product_code",
            "item_id", "item_no", "item_code", "sku", "sku_id", "sku_code",
            "article_id", "article_no", "material_id", "variant_id", "upc", "ean", "prod_id",
        ),
        required_for=("sales", "inventory"),
    ),
    "product_name": CanonicalField(
        name="product_name",
        label="Product Name / Description",
        expected_types=("text_or_id", "categorical"),
        domain="common",
        synonyms=(
            "product_name", "product_description", "product_desc", "item_name",
            "item_description", "sku_name", "description", "title", "product_title", "name",
        ),
    ),
    "category": CanonicalField(
        name="category",
        label="Category",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=(
            "category", "product_category", "item_category", "dept", "department",
            "merch_category", "product_group", "cat", "class",
        ),
    ),
    "subcategory": CanonicalField(
        name="subcategory",
        label="Subcategory",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=(
            "subcategory", "sub_category", "product_subcategory", "item_subcategory",
            "product_sub_category", "subclass", "sub_dept",
        ),
    ),
    "division": CanonicalField(
        name="division",
        label="Division / Brand",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=("division", "product_division", "brand", "business_unit", "line", "product_line"),
    ),
    "segment": CanonicalField(
        name="segment",
        label="Segment",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=("segment", "product_segment", "item_segment", "tier", "group_segment"),
    ),
    "store_id": CanonicalField(
        name="store_id",
        label="Store / Location ID",
        expected_types=("categorical", "text_or_id", "integer", "numeric_string"),
        domain="common",
        synonyms=(
            "store_id", "store", "store_no", "store_code", "branch_id", "branch",
            "location_id", "location", "warehouse_id", "warehouse", "site_id", "outlet_id", "shop_id",
        ),
    ),
    "store_type": CanonicalField(
        name="store_type",
        label="Store Type",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=("store_type", "location_type", "branch_type", "format", "store_format"),
    ),
    "supplier": CanonicalField(
        name="supplier",
        label="Supplier / Vendor",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=("supplier", "vendor", "supplier_name", "vendor_name", "supplier_id", "vendor_id", "manufacturer"),
    ),
    "sales_channel": CanonicalField(
        name="sales_channel",
        label="Sales Channel",
        expected_types=("categorical", "text_or_id"),
        domain="common",
        synonyms=("sales_channel", "channel", "order_channel", "distribution_channel", "marketplace"),
    ),
    # Sales roles
    "date": CanonicalField(
        name="date",
        label="Transaction / Sale Date",
        expected_types=("datetime", "date_string"),
        domain="sales",
        synonyms=(
            "date", "transaction_date", "order_date", "sale_date", "sales_date",
            "invoice_date", "trans_date", "txn_date", "day", "period_date", "timestamp",
        ),
        required_for=("sales",),
    ),
    "quantity": CanonicalField(
        name="quantity",
        label="Units / Quantity Sold",
        expected_types=("integer", "float", "numeric_string"),
        domain="sales",
        synonyms=(
            "sales", "units_sold", "quantity_sold", "qty_sold", "quantity", "qty",
            "units", "sold_qty", "demand", "order_qty", "volume", "num_units", "items_sold",
        ),
        required_for=("sales",),
    ),
    "revenue": CanonicalField(
        name="revenue",
        label="Sales Amount / Revenue",
        expected_types=("float", "integer", "numeric_string"),
        domain="sales",
        synonyms=(
            "sales_amount", "revenue", "total_sales", "net_sales", "gross_sales",
            "amount", "total_amount", "sales_value", "turnover", "line_total",
        ),
    ),
    "cost": CanonicalField(
        name="cost",
        label="COGS / Cost Amount",
        expected_types=("float", "integer", "numeric_string"),
        domain="sales",
        synonyms=("cogs", "cost_of_goods_sold", "cost_amount", "total_cost", "sales_cost", "cost"),
    ),
    "unit_price": CanonicalField(
        name="unit_price",
        label="Unit Selling Price",
        expected_types=("float", "integer", "numeric_string"),
        domain="sales",
        synonyms=(
            "unit_price", "selling_price", "price", "sale_price", "item_price",
            "retail_price", "mrp", "list_price",
        ),
    ),
    "transactions": CanonicalField(
        name="transactions",
        label="Number of Transactions",
        expected_types=("integer", "float", "numeric_string"),
        domain="sales",
        synonyms=("number_of_transactions", "num_transactions", "transactions", "order_count", "receipts", "txn_count"),
    ),
    "is_return": CanonicalField(
        name="is_return",
        label="Is Return Flag",
        expected_types=("boolean", "boolean_numeric", "categorical", "integer"),
        domain="sales",
        synonyms=("is_return", "return_flag", "returned", "is_refund", "refund_flag"),
    ),
    "return_reason": CanonicalField(
        name="return_reason",
        label="Return Reason",
        expected_types=("categorical", "text_or_id", "empty"),
        domain="sales",
        synonyms=("reason_of_return", "return_reason", "refund_reason", "return_code"),
    ),
    "sales_type": CanonicalField(
        name="sales_type",
        label="Sales / Promo Type",
        expected_types=("categorical", "text_or_id"),
        domain="sales",
        synonyms=("sales_type", "sale_type", "price_type", "promo_type", "promotion", "discount_type"),
    ),
    # Inventory roles
    "stock_qty": CanonicalField(
        name="stock_qty",
        label="Current Stock / Qty on Hand",
        expected_types=("integer", "float", "numeric_string"),
        domain="inventory",
        synonyms=(
            "qty_on_hand", "quantity_on_hand", "stock_qty", "stock_quantity", "on_hand",
            "current_stock", "inventory_level", "inventory_qty", "stock_level", "available_qty",
            "ending_inventory", "closing_stock", "stock", "soh", "available_stock",
        ),
        required_for=("inventory",),
    ),
    "snapshot_start_date": CanonicalField(
        name="snapshot_start_date",
        label="Snapshot Start Date",
        expected_types=("datetime", "date_string"),
        domain="inventory",
        synonyms=("start_date", "effective_date", "valid_from", "from_date", "effective_from", "period_start"),
    ),
    "snapshot_end_date": CanonicalField(
        name="snapshot_end_date",
        label="Snapshot End Date",
        expected_types=("datetime", "date_string"),
        domain="inventory",
        synonyms=("end_date", "expiry_date", "valid_to", "to_date", "effective_to", "period_end"),
    ),
    "snapshot_date": CanonicalField(
        name="snapshot_date",
        label="Inventory Snapshot Date",
        expected_types=("datetime", "date_string"),
        domain="inventory",
        synonyms=("snapshot_date", "inventory_date", "stock_date", "as_of_date", "report_date"),
    ),
    "stock_value": CanonicalField(
        name="stock_value",
        label="Stock Selling Value",
        expected_types=("float", "integer", "numeric_string"),
        domain="inventory",
        synonyms=("stocks_selling_amount", "stock_value", "inventory_value", "retail_value", "on_hand_value"),
    ),
    "stock_cost": CanonicalField(
        name="stock_cost",
        label="Cost of Stock",
        expected_types=("float", "integer", "numeric_string"),
        domain="inventory",
        synonyms=("cost_of_stocks", "stock_cost", "inventory_cost", "cost_value", "on_hand_cost"),
    ),
    "unit_selling_price": CanonicalField(
        name="unit_selling_price",
        label="Stock Unit Selling Price",
        expected_types=("float", "integer", "numeric_string"),
        domain="inventory",
        synonyms=("stock_unit_selling_price", "unit_selling_price", "retail_unit_price", "inv_unit_price"),
    ),
    "unit_cost_price": CanonicalField(
        name="unit_cost_price",
        label="Stock Unit Cost Price",
        expected_types=("float", "integer", "numeric_string"),
        domain="inventory",
        synonyms=("stock_unit_cost_price", "unit_cost_price", "unit_cost", "cost_per_unit", "cogs_per_unit"),
    ),
    "stock_status": CanonicalField(
        name="stock_status",
        label="Stock Status",
        expected_types=("categorical", "text_or_id"),
        domain="inventory",
        synonyms=("stock_status", "inventory_status", "item_status", "availability_status", "status"),
    ),
    "lead_time": CanonicalField(
        name="lead_time",
        label="Supplier Lead Time (days)",
        expected_types=("integer", "float", "numeric_string"),
        domain="inventory",
        synonyms=("lead_time", "lead_time_days", "supplier_lead_time", "replenishment_days", "delivery_days"),
    ),
    "reorder_point": CanonicalField(
        name="reorder_point",
        label="Reorder Point",
        expected_types=("integer", "float", "numeric_string"),
        domain="inventory",
        synonyms=("reorder_point", "rop", "reorder_level", "min_stock", "minimum_stock"),
    ),
    "safety_stock": CanonicalField(
        name="safety_stock",
        label="Safety Stock",
        expected_types=("integer", "float", "numeric_string"),
        domain="inventory",
        synonyms=("safety_stock", "buffer_stock", "reserve_stock"),
    ),
    "stockout_label": CanonicalField(
        name="stockout_label",
        label="Stockout Label (Ground Truth)",
        expected_types=("boolean", "boolean_numeric", "categorical", "integer"),
        domain="inventory",
        synonyms=("stockout", "is_stockout", "out_of_stock", "stockout_flag", "oos_flag"),
    ),
}


@dataclass
class MappingCandidate:
    source_column: str
    canonical_field: Optional[str]
    confidence: float
    inferred_type: str
    match_reason: str
    needs_review: bool


def _string_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _token_overlap(col_tokens: List[str], syn_tokens: List[str]) -> float:
    if not col_tokens or not syn_tokens:
        return 0.0
    s1, s2 = set(col_tokens), set(syn_tokens)
    inter = len(s1 & s2)
    if inter == 0:
        return 0.0
    return inter / len(s1 | s2)


def _type_compatibility(inferred: str, expected: Tuple[str, ...]) -> float:
    """Return a multiplier (0.25 .. 1.0) reflecting whether data type fits the canonical role."""
    if inferred == "empty":
        return 0.5  # Unknown because empty; don't hard-reject, flag for review
    if inferred in expected:
        return 1.0
    # Soft compatibilities
    numeric_group = {"integer", "float", "numeric_string", "boolean_numeric"}
    if inferred in numeric_group and any(t in numeric_group for t in expected):
        return 0.9
    if inferred in {"categorical", "text_or_id"} and any(t in {"categorical", "text_or_id"} for t in expected):
        return 0.95
    return 0.25


def detect_column_types(df: pd.DataFrame) -> Dict[str, str]:
    """Infer semantic data types for every column in the DataFrame."""
    return {col: infer_column_type(df[col]) for col in df.columns}


def detect_dataset_role(df: pd.DataFrame, mappings: List[MappingCandidate]) -> Dict[str, Any]:
    """Classify a dataset as sales, inventory, combined, or unknown."""
    matched = {
        m.canonical_field: m.confidence
        for m in mappings
        if m.canonical_field and m.confidence >= SUGGEST_CONFIDENCE_THRESHOLD
    }
    sales_signals = {"date", "quantity", "revenue", "cost", "transactions", "is_return", "sales_type"}
    inv_signals = {"stock_qty", "snapshot_start_date", "snapshot_end_date", "snapshot_date", "stock_value", "stock_cost", "stock_status"}

    sales_score = sum(matched.get(k, 0.0) for k in sales_signals)
    inv_score = sum(matched.get(k, 0.0) for k in inv_signals)

    has_sales_core = "date" in matched and "quantity" in matched
    has_inv_core = "stock_qty" in matched

    if has_sales_core and has_inv_core:
        role = "combined"
        explanation = "Contains both transaction sales fields (date, quantity) and inventory stock fields (stock_qty)."
    elif has_sales_core or (sales_score >= 1.5 and sales_score > inv_score * 1.2):
        role = "sales"
        explanation = f"Identified as a Sales/Demand dataset based on matched fields: {sorted(k for k in matched if k in sales_signals)}."
    elif has_inv_core or (inv_score >= 1.5 and inv_score > sales_score * 1.2):
        role = "inventory"
        explanation = f"Identified as an Inventory Snapshot dataset based on matched fields: {sorted(k for k in matched if k in inv_signals)}."
    else:
        role = "unknown"
        explanation = "Could not confidently determine dataset type. Please review and confirm column mappings manually."

    return {
        "role": role,
        "sales_score": round(sales_score, 2),
        "inventory_score": round(inv_score, 2),
        "explanation": explanation,
    }


def detect_schema(df: pd.DataFrame, target_role: Optional[str] = None) -> Dict[str, Any]:
    """Run universal schema detection on a DataFrame.

    Returns dict containing:
        - column_types: inferred semantic type per column
        - mappings: list of MappingCandidate dicts (one per source column)
        - auto_mapping: {canonical_field: source_column} for confident unique matches
        - review_required: list of source columns with uncertain matches
        - dataset_role: detected dataset classification
        - missing_required: canonical fields required for role that were not matched
    """
    col_types = detect_column_types(df)
    candidates: List[Tuple[float, str, str, str]] = []  # (score, source_col, canonical, reason)

    allowed_domains = {"common", "sales", "inventory"}
    if target_role == "sales":
        allowed_domains = {"common", "sales"}
    elif target_role == "inventory":
        allowed_domains = {"common", "inventory"}

    for col in df.columns:
        norm_col = normalize_col_name(col)
        col_toks = tokenize_col_name(col)
        inferred = col_types[col]

        for cname, field_def in CANONICAL_FIELDS.items():
            if field_def.domain not in allowed_domains:
                continue

            best_raw = 0.0
            best_reason = ""
            if norm_col == cname:
                best_raw = 1.0
                best_reason = f"Exact canonical match ('{cname}')"
            else:
                for syn in field_def.synonyms:
                    if norm_col == syn:
                        if 0.96 > best_raw:
                            best_raw = 0.96
                            best_reason = f"Synonym match ('{syn}')"
                    else:
                        tok_score = _token_overlap(col_toks, tokenize_col_name(syn))
                        seq_score = _string_similarity(norm_col, syn)
                        combined = max(seq_score, 0.55 * tok_score + 0.45 * seq_score)
                        if combined > best_raw:
                            best_raw = combined
                            best_reason = f"Fuzzy match to '{syn}' ({combined:.2f})"

            type_mult = _type_compatibility(inferred, field_def.expected_types)
            final_score = round(best_raw * type_mult, 3)
            if final_score >= SUGGEST_CONFIDENCE_THRESHOLD:
                reason = best_reason if type_mult >= 0.9 else f"{best_reason}; type mismatch ({inferred})"
                candidates.append((final_score, col, cname, reason))

    # Greedy 1-to-1 assignment by highest score
    candidates.sort(key=lambda x: x[0], reverse=True)
    assigned_cols = set()
    assigned_canon = set()
    col_assignment: Dict[str, MappingCandidate] = {}

    for score, col, cname, reason in candidates:
        if col in assigned_cols or cname in assigned_canon:
            continue
        assigned_cols.add(col)
        assigned_canon.add(cname)
        col_assignment[col] = MappingCandidate(
            source_column=col,
            canonical_field=cname,
            confidence=score,
            inferred_type=col_types[col],
            match_reason=reason,
            needs_review=score < AUTO_CONFIDENCE_THRESHOLD or col_types[col] == "empty",
        )

    mappings: List[MappingCandidate] = []
    for col in df.columns:
        if col in col_assignment:
            mappings.append(col_assignment[col])
        else:
            mappings.append(
                MappingCandidate(
                    source_column=col,
                    canonical_field=None,
                    confidence=0.0,
                    inferred_type=col_types[col],
                    match_reason="No confident canonical match found",
                    needs_review=False,
                )
            )

    role_info = detect_dataset_role(df, mappings)
    effective_role = target_role or role_info["role"]

    auto_mapping = {
        m.canonical_field: m.source_column
        for m in mappings
        if m.canonical_field and m.confidence >= AUTO_CONFIDENCE_THRESHOLD and m.inferred_type != "empty"
    }
    suggested_mapping = {
        m.canonical_field: m.source_column
        for m in mappings
        if m.canonical_field
    }
    review_required = [m.source_column for m in mappings if m.needs_review]

    missing_required = []
    if effective_role in ("sales", "inventory", "combined"):
        for cname, field_def in CANONICAL_FIELDS.items():
            req_roles = set(field_def.required_for)
            check = (effective_role in req_roles) or (effective_role == "combined" and bool(req_roles))
            if check and cname not in suggested_mapping:
                missing_required.append(cname)

    return {
        "column_types": col_types,
        "mappings": [m.__dict__ for m in mappings],
        "auto_mapping": auto_mapping,
        "suggested_mapping": suggested_mapping,
        "review_required": review_required,
        "dataset_role": role_info,
        "missing_required": missing_required,
    }


def apply_column_mapping(df: pd.DataFrame, canonical_to_source: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Rename mapped source columns to canonical names while preserving unmapped columns."""
    rename_map = {}
    for canonical, source in canonical_to_source.items():
        if source and source in df.columns and source != canonical:
            rename_map[source] = canonical
    return df.rename(columns=rename_map)


def find_common_join_keys(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    candidate_keys: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Discover compatible identifier columns between two canonicalized DataFrames."""
    if candidate_keys is None:
        candidate_keys = ["product_id", "store_id", "supplier", "category", "subcategory", "division", "segment", "sales_channel"]

    results = []
    for key in candidate_keys:
        if key in df_left.columns and key in df_right.columns:
            left_vals = set(df_left[key].dropna().astype(str).str.strip().unique())
            right_vals = set(df_right[key].dropna().astype(str).str.strip().unique())
            if not left_vals or not right_vals:
                continue
            common = left_vals & right_vals
            overlap_left = len(common) / len(left_vals) * 100.0
            overlap_right = len(common) / len(right_vals) * 100.0
            results.append(
                {
                    "column": key,
                    "left_unique": len(left_vals),
                    "right_unique": len(right_vals),
                    "common_unique": len(common),
                    "overlap_pct_left": round(overlap_left, 1),
                    "overlap_pct_right": round(overlap_right, 1),
                    "compatible": len(common) > 0,
                }
            )
    return results
