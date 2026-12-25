"""All 6 Interactive Dashboard Pages for SmartStock AI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from components.charts import (
    plot_actual_vs_predicted,
    plot_category_bar,
    plot_feature_importance,
    plot_history_and_forecast,
    plot_risk_distribution,
    plot_stock_vs_forecast_scatter,
    plot_trend_breakdown,
)
from modules.data_ingestion import (
    get_excel_sheet_names,
    load_dataset,
    merge_datasets,
    save_uploaded_file,
)
from modules.data_preprocessing import (
    aggregate_daily_demand,
    extract_product_metadata,
    preprocess_inventory,
    preprocess_sales,
)
from modules.data_validation import (
    generate_quality_report,
    validate_inventory_readiness,
    validate_sales_readiness,
)
from modules.demand_forecasting import (
    build_portfolio_forecast_table,
    forecast_product,
    train_and_forecast_series,
)
from modules.inventory_analysis import analyze_inventory
from modules.recommendations import generate_recommendations, summarize_portfolio_kpis
from modules.schema_detection import (
    CANONICAL_FIELDS,
    apply_column_mapping,
    detect_schema,
    find_common_join_keys,
)
from modules.stockout_risk import assess_stockout_risk
from utils.helpers import (
    PROCESSED_DIR,
    discover_local_datasets,
    format_currency,
    format_number,
    format_pct,
    save_metadata_json,
)


def _kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "#4F46E5",
    hero: bool = False,
    badge: str = "",
    tint: str = "#FFFFFF",
) -> str:
    cls = "ss-kpi-card hero" if hero else "ss-kpi-card"
    border_style = f"border-left: 5px solid {accent}; background: {tint};" if hero else f"border-top: 2px solid {accent}33;"
    badge_html = (
        f'<span class="ss-kpi-pill" style="background:{accent}1A; color:{accent};">{badge}</span>'
        if badge
        else ""
    )
    value_color = accent if hero else "#0F172A"
    return (
        f'<div class="{cls}" style="{border_style}">'
        f"{badge_html}"
        f'<div class="ss-kpi-label">{label}</div>'
        f'<div class="ss-kpi-value" style="color:{value_color};">{value}</div>'
        f'<div class="ss-kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def _section_header(eyebrow: str, title: str) -> None:
    st.markdown(
        f"""
        <div class="ss-section-eyebrow">{eyebrow}</div>
        <div class="ss-section-title">{title}</div>
        """,
        unsafe_allow_html=True,
    )


def _page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom: 18px;">
            <h1 style="margin: 0; font-size: 28px; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">{title}</h1>
            <p style="margin: 4px 0 0 0; font-size: 14px; color: #64748B;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _require_dataset_banner(missing_label: str, capability: str) -> None:
    st.warning(
        f"**Required dataset not uploaded:** Upload a **{missing_label} dataset** in **Data Integration** "
        f"to unlock {capability}."
    )
    if st.button("Go to Data Integration", type="primary", key=f"goto_di_{missing_label}_{capability[:8]}"):
        st.session_state["current_page"] = "Data Integration"
        st.rerun()


def _has_sales() -> bool:
    s = st.session_state.get("clean_sales")
    return s is not None and not s.empty


def _has_inv() -> bool:
    i = st.session_state.get("inv_snapshot")
    return i is not None and not i.empty


def _require_sales_data() -> bool:
    if not _has_sales():
        _require_dataset_banner("Sales", "demand forecasting and historical sales analytics")
        return False
    return True


def run_end_to_end_pipeline(
    raw_sales: Optional[pd.DataFrame],
    sales_mapping: Optional[Dict[str, Optional[str]]],
    sales_filename: Optional[str],
    raw_inv: Optional[pd.DataFrame],
    inv_mapping: Optional[Dict[str, Optional[str]]],
    inv_filename: Optional[str],
    config: Dict[str, Any],
) -> None:
    """Apply confirmed mappings and run whatever analytics the provided dataset(s) support.

    Supports:
      - Sales only (forecasting + demand trends; inventory/risk marked unavailable)
      - Inventory only (stock snapshot analytics; forecasting/risk marked unavailable)
      - Both Sales & Inventory (full end-to-end intelligence)
    """
    if raw_sales is None and raw_inv is None:
        raise ValueError("Please provide at least one dataset (Sales or Inventory).")

    clean_sales = None
    sales_log = None
    product_meta = pd.DataFrame()
    if raw_sales is not None and sales_mapping:
        mapped_sales = apply_column_mapping(raw_sales, sales_mapping)
        sales_ready = validate_sales_readiness(mapped_sales)
        if not sales_ready["ready"]:
            raise ValueError("Sales dataset is not ready: " + " | ".join(sales_ready["issues"]))
        clean_sales, sales_log = preprocess_sales(
            mapped_sales,
            return_mode=config.get("return_mode", "gross_only"),
        )
        product_meta = extract_product_metadata(clean_sales)

    inv_snapshot = None
    inv_detail = None
    inv_log = None
    if raw_inv is not None and inv_mapping:
        mapped_inv = apply_column_mapping(raw_inv, inv_mapping)
        inv_ready = validate_inventory_readiness(mapped_inv)
        if not inv_ready["ready"]:
            if clean_sales is None:
                raise ValueError("Inventory dataset is not ready: " + " | ".join(inv_ready["issues"]))
            st.warning("Inventory dataset skipped: " + " | ".join(inv_ready["issues"]))
        else:
            inv_snapshot, inv_detail, inv_log = preprocess_inventory(mapped_inv)
            inv_meta = extract_product_metadata(inv_detail)
            if product_meta.empty:
                product_meta = inv_meta
            elif not inv_meta.empty:
                extra_cols = [c for c in inv_meta.columns if c == "product_id" or c not in product_meta.columns]
                if len(extra_cols) > 1:
                    product_meta = product_meta.merge(inv_meta[extra_cols], on="product_id", how="left")

    inv_analysis = None
    rec_table = pd.DataFrame()
    portfolio_ml = None

    if clean_sales is not None:
        portfolio_df = build_portfolio_forecast_table(clean_sales, max_ml_products=25)
        inv_analysis = analyze_inventory(portfolio_df, inventory_snapshot=inv_snapshot, product_meta=product_meta)
        risk_table = assess_stockout_risk(
            inv_analysis["table"],
            high_risk_days=config.get("high_risk_days", 10.0),
            medium_risk_days=config.get("med_risk_days", 21.0),
        )
        rec_table = generate_recommendations(
            risk_table,
            planning_horizon_days=config.get("planning_horizon", 30),
            safety_buffer_pct=config.get("safety_buffer_pct", 15.0),
        )
        agg_daily = aggregate_daily_demand(clean_sales, product_id=None, fill_missing_days=True)
        portfolio_ml = train_and_forecast_series(agg_daily, horizons=(7, 15, 30), save_label="portfolio")
    elif inv_snapshot is not None:
        # Inventory-only mode: attach metadata to snapshot for display
        inv_only_table = inv_snapshot.copy()
        if not product_meta.empty:
            extra_cols = [c for c in product_meta.columns if c == "product_id" or c not in inv_only_table.columns]
            if len(extra_cols) > 1:
                inv_only_table = inv_only_table.merge(product_meta[extra_cols], on="product_id", how="left")
        rec_table = inv_only_table

    # Persist outputs locally (ready for future DB adapter replacement)
    try:
        if not rec_table.empty:
            rec_table.to_csv(PROCESSED_DIR / "latest_recommendations.csv", index=False)
        save_metadata_json("latest_pipeline_run.json", {
            "timestamp": datetime.now().isoformat(),
            "sales_filename": sales_filename if clean_sales is not None else None,
            "inv_filename": inv_filename if inv_snapshot is not None else None,
            "sales_log": sales_log,
            "inv_log": inv_log,
            "config": config,
            "unavailable_fields": inv_analysis["unavailable_fields"] if inv_analysis else ["sales_history", "demand_forecast", "stockout_risk"],
        })
    except Exception:
        pass

    # Store fresh state (explicitly clearing whichever dataset was NOT supplied!)
    st.session_state["clean_sales"] = clean_sales
    st.session_state["sales_log"] = sales_log
    st.session_state["sales_filename"] = sales_filename if clean_sales is not None else None
    st.session_state["inv_snapshot"] = inv_snapshot
    st.session_state["inv_detail"] = inv_detail
    st.session_state["inv_log"] = inv_log
    st.session_state["inv_filename"] = inv_filename if inv_snapshot is not None else None
    st.session_state["inv_analysis"] = inv_analysis
    st.session_state["rec_table"] = rec_table
    st.session_state["portfolio_ml"] = portfolio_ml
    st.session_state["active_config"] = dict(config)


def recompute_recommendations_if_needed(config: Dict[str, Any]) -> None:
    """Quickly re-run risk & reorder rules if sidebar parameters changed."""
    prev = st.session_state.get("active_config")
    inv_analysis = st.session_state.get("inv_analysis")
    if not prev or inv_analysis is None:
        return
    keys_fast = ("planning_horizon", "safety_buffer_pct", "high_risk_days", "med_risk_days")
    if any(prev.get(k) != config.get(k) for k in keys_fast):
        risk_table = assess_stockout_risk(
            inv_analysis["table"],
            high_risk_days=config["high_risk_days"],
            medium_risk_days=config["med_risk_days"],
        )
        rec_table = generate_recommendations(
            risk_table,
            planning_horizon_days=config["planning_horizon"],
            safety_buffer_pct=config["safety_buffer_pct"],
        )
        st.session_state["rec_table"] = rec_table
        st.session_state["active_config"] = dict(prev, **{k: config[k] for k in keys_fast})


# ---------------------------------------------------------------------------
# PAGE A: OVERVIEW
# ---------------------------------------------------------------------------
def render_overview(config: Dict[str, Any]) -> None:
    _page_header(
        "Executive Inventory Overview",
        "Real-time demand forecasting, stock coverage, and prioritized inventory risks across your product portfolio.",
    )
    has_sales = _has_sales()
    has_inv = _has_inv()
    if not has_sales and not has_inv:
        _require_dataset_banner("Sales or Inventory", "analytics and forecasting")
        return

    if not has_sales and has_inv:
        inv_snap: pd.DataFrame = st.session_state["inv_snapshot"]
        inv_detail: Optional[pd.DataFrame] = st.session_state.get("inv_detail")
        rec_df: pd.DataFrame = st.session_state.get("rec_table", inv_snap)
        total_stock = float(inv_snap["current_stock"].sum())
        zero_locs = int(inv_snap["zero_stock_locations"].sum()) if "zero_stock_locations" in inv_snap.columns else 0
        neg_locs = int(inv_snap["negative_stock_locations"].sum()) if "negative_stock_locations" in inv_snap.columns else 0
        stock_val = float(inv_snap["stock_value"].sum()) if "stock_value" in inv_snap.columns and inv_snap["stock_value"].notna().any() else None

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown(_kpi_card("Products in Stock", format_number(inv_snap["product_id"].nunique()), f"{len(inv_detail):,} active rows" if inv_detail is not None else "", "#4F46E5"), unsafe_allow_html=True)
        c2.markdown(_kpi_card("Current Stock", f"{format_number(total_stock)} units", format_currency(stock_val) + " value" if stock_val is not None else "Value N/A", "#0EA5E9"), unsafe_allow_html=True)
        c3.markdown(_kpi_card("Zero-Stock Locations", format_number(zero_locs), "Out of stock", "#F59E0B"), unsafe_allow_html=True)
        c4.markdown(_kpi_card("Negative-Stock Locs", format_number(neg_locs), "Adjustment needed", "#EF4444"), unsafe_allow_html=True)
        c5.markdown(_kpi_card("Demand Forecast", "N/A", "Sales dataset not uploaded", "#94A3B8"), unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        _require_dataset_banner("Sales", "historical sales, 7/15/30-day demand forecasts, days of supply, and stockout risk analysis")
        if inv_detail is not None and "category" in inv_detail.columns:
            st.plotly_chart(plot_category_bar(inv_detail, group_col="category", metric_col="stock_qty"), use_container_width=True)
        st.markdown("#### Current Inventory Snapshot (Lowest Stock First)")
        show_cols = [c for c in ("product_id", "category", "current_stock", "active_stores", "zero_stock_locations", "negative_stock_locations", "stock_value") if c in rec_df.columns]
        st.dataframe(rec_df.sort_values("current_stock", ascending=True)[show_cols].head(50), use_container_width=True, hide_index=True)
        return

    recompute_recommendations_if_needed(config)
    sales_df: pd.DataFrame = st.session_state["clean_sales"]
    rec_df: pd.DataFrame = st.session_state["rec_table"]
    inv_analysis: Dict[str, Any] = st.session_state["inv_analysis"]
    portfolio_ml: Dict[str, Any] = st.session_state["portfolio_ml"]
    kpis = summarize_portfolio_kpis(rec_df, sales_df)

    # Interactive horizon switcher right at the top of Overview
    h_col1, h_col2 = st.columns([2.2, 1])
    with h_col1:
        _section_header("EXECUTIVE SNAPSHOT", "What Needs Your Attention Right Now")
    with h_col2:
        horizon_choice = st.radio(
            "Forecast Horizon",
            options=[7, 15, 30],
            index=2,
            format_func=lambda d: f"{d} Days",
            horizontal=True,
            key="ov_horizon",
        )
    fc_key = f"forecast_{horizon_choice}d"
    fc_val = kpis[fc_key]

    # Tier 1: TWO high-weight HERO focal cards (Risk Action + Selected Horizon Forecast)
    hero_l, hero_r = st.columns(2)
    with hero_l:
        if inv_analysis["has_inventory"]:
            hero_l.markdown(
                _kpi_card(
                    "High-Risk Products",
                    format_number(kpis["high_risk_count"]),
                    f"+ {format_number(kpis['medium_risk_count'])} Medium Risk ({format_number(kpis['attention_count'])} total needing attention)",
                    accent="#DC2626",
                    hero=True,
                    badge="ACTION REQUIRED",
                    tint="#FEF2F2",
                ),
                unsafe_allow_html=True,
            )
        else:
            hero_l.markdown(
                _kpi_card(
                    "High-Risk Products",
                    "Unavailable",
                    "Upload an Inventory dataset to unlock stockout risk",
                    accent="#64748B",
                    hero=True,
                    badge="INVENTORY MISSING",
                    tint="#F8FAFC",
                ),
                unsafe_allow_html=True,
            )
    with hero_r:
        hero_r.markdown(
            _kpi_card(
                f"{horizon_choice}-Day Forecasted Demand",
                f"{format_number(fc_val)} units",
                f"Portfolio velocity: {format_number(fc_val / horizon_choice, 1)} units/day · Best model: {portfolio_ml.get('best_model', 'Baseline')}",
                accent="#4F46E5",
                hero=True,
                badge="DEMAND FORECAST",
                tint="#EEF2FF",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # Tier 2: Quieter supporting KPI strip (lower visual weight)
    s1, s2, s3 = st.columns(3)
    s1.markdown(_kpi_card("Products Analyzed", format_number(kpis["total_products"]), f"{len(sales_df):,} clean sales rows", "#475569"), unsafe_allow_html=True)
    s2.markdown(_kpi_card("Historical Sales", f"{format_number(kpis['total_hist_sales'])} units", format_currency(kpis["total_revenue"]) + " revenue" if kpis["total_revenue"] is not None else "Revenue N/A", "#475569"), unsafe_allow_html=True)
    stock_lbl = f"{format_number(kpis['total_current_stock'])} units" if kpis["total_current_stock"] is not None else "Unavailable"
    s3.markdown(_kpi_card("Current Stock on Hand", stock_lbl, f"Suggested reorder: {format_number(kpis['total_suggested_reorder'])} units" if kpis["total_suggested_reorder"] is not None else "No inventory snapshot", "#475569"), unsafe_allow_html=True)

    if inv_analysis.get("unavailable_fields"):
        missing_str = ", ".join(f.replace("_", " ") for f in inv_analysis["unavailable_fields"])
        st.caption(
            f"ℹ️ **Data Transparency:** Not present in uploaded dataset(s): `{missing_str}`. "
            "No missing fields are fabricated — risk scoring is rule-based."
        )

    # Tier 3: Primary Chart + Secondary Risk Breakdown
    _section_header("PERFORMANCE & RISK", "Demand Trajectory vs Portfolio Risk")
    col_left, col_right = st.columns([1.65, 1])
    with col_left:
        if portfolio_ml.get("status") == "ok":
            best = portfolio_ml["best_model"]
            fc_slice = portfolio_ml["forecasts"][best].head(horizon_choice)
            st.plotly_chart(
                plot_history_and_forecast(
                    portfolio_ml["history"],
                    fc_slice,
                    model_name=best,
                    title=f"Total Portfolio Demand & {horizon_choice}-Day Forecast ({best})",
                ),
                use_container_width=True,
            )
            m = portfolio_ml["metrics"][best]
            st.caption(
                f"Chronological holdout ({portfolio_ml['test_rows']} days from {portfolio_ml['split_date']}): "
                f"**MAE = {m['mae']}**, **RMSE = {m['rmse']}**, **R² = {m['r2']}**, **WAPE = {m['wape']}%**"
            )
        else:
            st.warning(f"Portfolio ML forecast unavailable: {portfolio_ml.get('reason')}")

    with col_right:
        st.plotly_chart(plot_risk_distribution(rec_df), use_container_width=True)

    # Tier 4: Actionable Priority Table with Interactive Filters & Progress Bars
    f_l, f_r = st.columns([2, 1.3])
    with f_l:
        _section_header("ACTION QUEUE", "Priority Products Requiring Attention")
    with f_r:
        attn_mode = st.radio(
            "Risk Filter",
            options=["High + Medium", "High Risk Only", "Medium Risk Only"],
            horizontal=True,
            key="ov_attn_filter",
        )

    if attn_mode == "High Risk Only":
        risk_set = ["High Risk"]
    elif attn_mode == "Medium Risk Only":
        risk_set = ["Medium Risk"]
    else:
        risk_set = ["High Risk", "Medium Risk"]

    attn = rec_df.loc[rec_df["risk_level"].isin(risk_set)].sort_values(
        ["risk_score", "forecast_30d"], ascending=[False, False]
    )
    if attn.empty:
        st.success("No products match this risk filter with current thresholds and inventory data.")
    else:
        display_cols = [
            c for c in (
                "product_id", "category", "risk_level", "risk_score",
                "current_stock", "forecast_30d", "days_of_supply",
                "suggested_reorder_qty", "recommended_action",
            )
            if c in attn.columns
        ]
        st.dataframe(
            attn[display_cols].head(20),
            use_container_width=True,
            hide_index=True,
            column_config={
                "risk_score": st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0,
                    max_value=100,
                    format="%.0f",
                ),
                "current_stock": st.column_config.NumberColumn("Stock", format="%.0f"),
                "forecast_30d": st.column_config.NumberColumn("30d Forecast", format="%.1f"),
                "days_of_supply": st.column_config.NumberColumn("Days Supply", format="%.1f d"),
                "suggested_reorder_qty": st.column_config.NumberColumn("Reorder Qty", format="%.0f"),
            },
        )
        act_c1, act_c2, _ = st.columns([1.1, 1.1, 2])
        if act_c1.button("Open Full Risk Analysis →", use_container_width=True):
            st.session_state["current_page"] = "Risk Analysis"
            st.rerun()
        if act_c2.button("Explore Demand Forecasting →", use_container_width=True):
            st.session_state["current_page"] = "Demand Forecasting"
            st.rerun()

    # Tier 5: Deeper Exploration inside clean collapsible/secondary row
    _section_header("PORTFOLIO BREAKDOWN", "Categories & Demand Trends")
    col_a, col_b = st.columns(2)
    with col_a:
        cat_col = "category" if "category" in sales_df.columns else ("division" if "division" in sales_df.columns else None)
        if cat_col:
            st.plotly_chart(plot_category_bar(sales_df, group_col=cat_col, metric_col="quantity"), use_container_width=True)
        else:
            st.plotly_chart(plot_trend_breakdown(rec_df), use_container_width=True)
    with col_b:
        st.plotly_chart(plot_trend_breakdown(rec_df), use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE B: DEMAND FORECASTING
# ---------------------------------------------------------------------------
def render_demand_forecasting(config: Dict[str, Any]) -> None:
    _page_header(
        "Demand Forecasting (ML Pipeline)",
        "Compare Linear Regression (baseline) vs Random Forest Regressor using strict chronological validation and leak-free lag/rolling features.",
    )
    if not _require_sales_data():
        return

    sales_df: pd.DataFrame = st.session_state["clean_sales"]
    rec_df: pd.DataFrame = st.session_state["rec_table"]

    # Selector: Portfolio or specific product sorted by volume
    top_products = (
        sales_df.groupby("product_id")["quantity"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    options = ["ALL PRODUCTS (Total Portfolio)"] + top_products

    col_sel, col_model = st.columns([2, 1])
    with col_sel:
        selection = st.selectbox("Select Scope / Product ID", options=options, index=0)
    with col_model:
        model_choice = st.selectbox("Display Forecast Model", ["Best (Lowest RMSE)", "Random Forest", "Linear Regression"], index=0)

    is_portfolio = selection == "ALL PRODUCTS (Total Portfolio)"
    with st.spinner("Running chronological ML demand forecast..."):
        if is_portfolio:
            result = st.session_state.get("portfolio_ml")
            if result is None:
                daily = aggregate_daily_demand(sales_df, None, fill_missing_days=True)
                result = train_and_forecast_series(daily, horizons=(7, 15, 30))
        else:
            result = forecast_product(sales_df, product_id=selection, horizons=(7, 15, 30))

    if result["status"] != "ok":
        st.warning(f"⚠️ **Insufficient Historical Data for ML Forecasting** — {result.get('reason')}")
        if result.get("historical_avg_daily") is not None:
            st.info(
                f"Observed days: **{result['n_days']}** · Active sales days: **{result['n_nonzero_days']}** · "
                f"Historical daily average: **{result['historical_avg_daily']} units/day**. "
                "Collect more sales history before relying on ML forecasts for this product."
            )
        daily = aggregate_daily_demand(sales_df, None if is_portfolio else selection, fill_missing_days=True)
        if not daily.empty:
            st.line_chart(daily.set_index("date")["quantity"])
        return

    chosen_model = result["best_model"] if model_choice == "Best (Lowest RMSE)" else model_choice
    ht = result["horizon_totals"][chosen_model]
    best_m = result["metrics"][chosen_model]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Next 7 Days", f"{format_number(ht[7], 1)} units", f"Model: {chosen_model}", "#4F46E5"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Next 15 Days", f"{format_number(ht[15], 1)} units", f"Avg {ht[15]/15:.2f} / day", "#0EA5E9"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Next 30 Days", f"{format_number(ht[30], 1)} units", f"Avg {ht[30]/30:.2f} / day", "#8B5CF6"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Holdout RMSE", format_number(best_m["rmse"], 2), f"MAE: {best_m['mae']} · R²: {best_m['r2']}", "#10B981"), unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    st.plotly_chart(
        plot_history_and_forecast(
            result["history"],
            result["forecasts"][chosen_model],
            model_name=chosen_model,
            title=f"{selection}: Actual Demand vs 30-Day Future Forecast ({chosen_model})",
            tail_days=120,
        ),
        use_container_width=True,
    )

    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        st.plotly_chart(
            plot_actual_vs_predicted(
                result["test_predictions"],
                title=f"Chronological Validation ({result['split_date']} onward, {result['test_rows']} days)",
            ),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(plot_feature_importance(result["feature_importance"]), use_container_width=True)

    st.markdown("#### Model Performance Comparison (Chronological Test Split)")
    metrics_rows = []
    for m_name, m_vals in result["metrics"].items():
        metrics_rows.append({
            "Model": m_name + (" ⭐" if m_name == result["best_model"] else ""),
            "MAE": m_vals["mae"],
            "RMSE": m_vals["rmse"],
            "R²": m_vals["r2"],
            "WAPE (%)": m_vals["wape"],
            "Test Samples": m_vals["n_samples"],
            "7d Forecast": result["horizon_totals"][m_name][7],
            "15d Forecast": result["horizon_totals"][m_name][15],
            "30d Forecast": result["horizon_totals"][m_name][30],
        })
    st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

    with st.expander("View Daily Future Forecast Table (Next 30 Days)"):
        fc_tbl = result["forecasts"][chosen_model].copy()
        fc_tbl["date"] = pd.to_datetime(fc_tbl["date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(fc_tbl, use_container_width=True, hide_index=True)

    st.markdown("#### Product-Wise Forecast Summary (Portfolio)")
    f_cols = [
        c for c in ("product_id", "category", "total_units_sold", "forecast_7d", "forecast_15d",
                    "forecast_30d", "forecast_method", "model_rmse", "model_mae")
        if c in rec_df.columns
    ]
    st.dataframe(rec_df[f_cols].head(100), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE C: INVENTORY ANALYTICS
# ---------------------------------------------------------------------------
def render_inventory_analytics(config: Dict[str, Any]) -> None:
    _page_header(
        "Inventory Analytics & Reorder Planning",
        "Analyze current stock coverage, demand shifts, anomalies, and transparent reorder recommendations.",
    )
    has_sales = _has_sales()
    has_inv = _has_inv()
    if not has_sales and not has_inv:
        _require_dataset_banner("Sales or Inventory", "inventory analytics")
        return

    if not has_sales and has_inv:
        inv_snap: pd.DataFrame = st.session_state["inv_snapshot"]
        inv_detail: Optional[pd.DataFrame] = st.session_state.get("inv_detail")
        rec_df: pd.DataFrame = st.session_state.get("rec_table", inv_snap)
        total_stock = float(inv_snap["current_stock"].sum())
        zero_locs = int(inv_snap["zero_stock_locations"].sum()) if "zero_stock_locations" in inv_snap.columns else 0
        neg_locs = int(inv_snap["negative_stock_locations"].sum()) if "negative_stock_locations" in inv_snap.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(_kpi_card("Products in Snapshot", format_number(inv_snap["product_id"].nunique()), "Active SKUs", "#4F46E5"), unsafe_allow_html=True)
        c2.markdown(_kpi_card("Current Stock", f"{format_number(total_stock)} units", "Active snapshot total", "#0EA5E9"), unsafe_allow_html=True)
        c3.markdown(_kpi_card("Zero-Stock Locations", format_number(zero_locs), "Count at 0 qty", "#F59E0B"), unsafe_allow_html=True)
        c4.markdown(_kpi_card("Negative-Stock Locs", format_number(neg_locs), "Count below 0 qty", "#EF4444"), unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        _require_dataset_banner("Sales", "demand trends, days of supply, and reorder quantity calculations")
        if inv_detail is not None and "category" in inv_detail.columns:
            st.plotly_chart(plot_category_bar(inv_detail, group_col="category", metric_col="stock_qty"), use_container_width=True)
        st.markdown("#### Product-Level Current Inventory")
        show_cols = [c for c in ("product_id", "category", "current_stock", "active_stores", "zero_stock_locations", "negative_stock_locations", "stock_value", "stock_cost", "unit_selling_price", "unit_cost_price") if c in rec_df.columns]
        st.dataframe(rec_df.sort_values("current_stock", ascending=True)[show_cols].head(200), use_container_width=True, hide_index=True)
        return

    recompute_recommendations_if_needed(config)
    rec_df: pd.DataFrame = st.session_state["rec_table"]
    inv_analysis: Dict[str, Any] = st.session_state["inv_analysis"]
    highlights = inv_analysis.get("highlights", {})

    if not inv_analysis["has_inventory"]:
        st.warning(
            "No inventory snapshot dataset is currently loaded. Sales-based trend analytics are shown below, "
            "but **current stock, days of supply, and reorder quantities are unavailable** until you upload an inventory file in Data Integration."
        )
    elif not inv_analysis["has_lead_time"]:
        st.info(
            "ℹ️ Supplier **lead time**, **reorder point**, and **safety stock** columns were not found in your uploaded inventory data. "
            f"Reorder quantities are calculated using your sidebar planning horizon (**{config['planning_horizon']} days**) "
            f"plus **{config['safety_buffer_pct']:.0f}% safety buffer**."
        )

    c1, c2, c3, c4 = st.columns(4)
    total_stock = rec_df["current_stock"].sum() if "current_stock" in rec_df.columns and rec_df["current_stock"].notna().any() else None
    total_reorder = rec_df["suggested_reorder_qty"].sum() if "suggested_reorder_qty" in rec_df.columns and rec_df["suggested_reorder_qty"].notna().any() else None
    c1.markdown(_kpi_card("Current Stock", format_number(total_stock) + " units" if total_stock is not None else "Unavailable", "Active snapshot total", "#4F46E5"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Suggested Reorder", format_number(total_reorder) + " units" if total_reorder is not None else "Unavailable", f"Horizon: {config['planning_horizon']}d", "#0EA5E9"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Increasing Demand", format_number(len(highlights.get("increasing", []))), "≥ +25% vs prior 30d", "#10B981"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Declining Demand", format_number(len(highlights.get("declining", []))), "≤ -25% vs prior 30d", "#F59E0B"), unsafe_allow_html=True)

    if inv_analysis["has_inventory"]:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.plotly_chart(plot_stock_vs_forecast_scatter(rec_df), use_container_width=True)

    st.markdown("#### Demand Behavior & Inventory Insights")
    t1, t2, t3, t4, t5 = st.tabs([
        "Reorder Recommendations",
        "Increasing Demand",
        "Declining Demand",
        "Unusually High Demand",
        "Low Historical Sales",
    ])
    disp_cols = [
        c for c in (
            "product_id", "category", "current_stock", "units_last_30d", "demand_trend_pct",
            "forecast_30d", "days_of_supply", "suggested_reorder_qty", "recommended_action", "reorder_basis",
        )
        if c in rec_df.columns
    ]

    with t1:
        action_df = rec_df.sort_values(["suggested_reorder_qty", "forecast_30d"], ascending=[False, False], na_position="last")
        st.dataframe(action_df[disp_cols].head(200), use_container_width=True, hide_index=True)
    with t2:
        st.dataframe(highlights.get("increasing", pd.DataFrame())[ [c for c in disp_cols if c in highlights.get("increasing", pd.DataFrame()).columns] ].head(100), use_container_width=True, hide_index=True)
    with t3:
        st.dataframe(highlights.get("declining", pd.DataFrame())[ [c for c in disp_cols if c in highlights.get("declining", pd.DataFrame()).columns] ].head(100), use_container_width=True, hide_index=True)
    with t4:
        st.dataframe(highlights.get("unusually_high", pd.DataFrame())[ [c for c in disp_cols if c in highlights.get("unusually_high", pd.DataFrame()).columns] ].head(100), use_container_width=True, hide_index=True)
    with t5:
        st.dataframe(highlights.get("low_sales", pd.DataFrame())[ [c for c in disp_cols if c in highlights.get("low_sales", pd.DataFrame()).columns] ].head(100), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE D: RISK ANALYSIS
# ---------------------------------------------------------------------------
def render_risk_analysis(config: Dict[str, Any]) -> None:
    _page_header(
        "Stockout Risk Analysis",
        "Transparent, auditable risk classification explaining every High, Medium, and Low risk product.",
    )
    has_sales = _has_sales()
    has_inv = _has_inv()
    if not has_sales and not has_inv:
        _require_dataset_banner("Sales and Inventory", "stockout risk classification")
        return
    if not has_sales:
        _require_dataset_banner("Sales", "forecasted demand required to compute stockout risk")
        return
    if not has_inv:
        _require_dataset_banner("Inventory", "current stock quantities required to compute stockout risk")
        return

    recompute_recommendations_if_needed(config)
    rec_df: pd.DataFrame = st.session_state["rec_table"]
    inv_analysis: Dict[str, Any] = st.session_state["inv_analysis"]

    st.info(
        "**Methodology Note:** Because no ground-truth stockout labels were found in the uploaded dataset, "
        "this module uses a **transparent rule-based risk engine** (not a fabricated supervised ML classifier) "
        f"using current stock, forecasted demand, demand acceleration, and thresholds (High ≤ {config['high_risk_days']:.0f}d, Medium ≤ {config['med_risk_days']:.0f}d of supply)."
    )

    counts = rec_df["risk_level"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("High Risk", format_number(counts.get("High Risk", 0)), "Immediate stockout exposure", "#EF4444"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Medium Risk", format_number(counts.get("Medium Risk", 0)), "Monitor & plan reorder", "#F59E0B"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Low Risk", format_number(counts.get("Low Risk", 0)), "Healthy stock coverage", "#10B981"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Unavailable", format_number(counts.get("Unavailable", 0)), "Missing inventory qty", "#94A3B8"), unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 1.5])
    with col_l:
        st.plotly_chart(plot_risk_distribution(rec_df), use_container_width=True)
    with col_r:
        risk_filter = st.multiselect(
            "Filter by Risk Level",
            options=["High Risk", "Medium Risk", "Low Risk", "Unavailable"],
            default=["High Risk", "Medium Risk"],
        )
        search_q = st.text_input("Search Product ID or Category", "")

    filtered = rec_df.loc[rec_df["risk_level"].isin(risk_filter)] if risk_filter else rec_df
    if search_q.strip():
        q = search_q.strip().lower()
        mask = filtered["product_id"].astype(str).str.lower().str.contains(q)
        if "category" in filtered.columns:
            mask |= filtered["category"].astype(str).str.lower().str.contains(q)
        filtered = filtered.loc[mask]

    filtered = filtered.sort_values("risk_score", ascending=False, na_position="last")
    cols = [
        c for c in (
            "product_id", "category", "risk_level", "risk_score", "current_stock",
            "forecast_30d", "days_of_supply", "demand_trend_pct", "risk_reasons",
        )
        if c in filtered.columns
    ]
    st.dataframe(filtered[cols].head(300), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE E: DATA INTEGRATION ENGINE
# ---------------------------------------------------------------------------
def _render_mapping_editor(
    df: pd.DataFrame,
    detection: Dict[str, Any],
    domain: str,
    key_prefix: str,
) -> Dict[str, Optional[str]]:
    """Render automatic detection table + manual override dropdowns."""
    st.markdown(f"**Detected Role:** `{detection['dataset_role']['role'].upper()}` — {detection['dataset_role']['explanation']}")

    # Show detection summary table
    summary_rows = []
    for m in detection["mappings"]:
        status_badge = "⚠️ Review" if m["needs_review"] else ("✅ Auto" if m["canonical_field"] else "— Unmapped")
        summary_rows.append({
            "Source Column": m["source_column"],
            "Detected Type": m["inferred_type"],
            "Suggested Role": m["canonical_field"] or "(ignore)",
            "Confidence": f"{m['confidence']*100:.0f}%" if m["canonical_field"] else "—",
            "Status": status_badge,
            "Match Reason": m["match_reason"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True, height=260)

    if detection["review_required"]:
        st.warning(
            f"Uncertain match(es) detected for: **{', '.join(detection['review_required'])}**. "
            "Please confirm or adjust the mappings below before running the pipeline."
        )

    allowed_fields = [
        f for f in CANONICAL_FIELDS.values()
        if f.domain in ("common", domain)
    ]
    source_options = ["(None / Not Mapped)"] + list(df.columns)
    suggested = detection["suggested_mapping"]

    confirmed: Dict[str, Optional[str]] = {}
    with st.expander("Manual Column Mapping (Review & Override)", expanded=bool(detection["review_required"] or detection["missing_required"])):
        cols_grid = st.columns(3)
        for idx, field_def in enumerate(allowed_fields):
            default_src = suggested.get(field_def.name)
            default_idx = source_options.index(default_src) if default_src in source_options else 0
            label_star = " *" if domain in field_def.required_for else ""
            chosen = cols_grid[idx % 3].selectbox(
                f"{field_def.label}{label_star}",
                options=source_options,
                index=default_idx,
                key=f"{key_prefix}_map_{field_def.name}",
                help=f"Canonical role: `{field_def.name}`",
            )
            confirmed[field_def.name] = None if chosen == "(None / Not Mapped)" else chosen

    return confirmed


def _render_quality_section(df: pd.DataFrame, name: str, required_cols: List[str]) -> None:
    report = generate_quality_report(df, dataset_name=name, required_columns=required_cols)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows", f"{report['total_rows']:,}")
    q2.metric("Columns", f"{report['total_columns']:,}")
    q3.metric("Completeness", f"{report['completeness_pct']}%")
    q4.metric("Quality Score", f"{report['quality_score']}/100")

    if report["exact_duplicates"] > 0:
        st.warning(f"Exact duplicate rows found: {report['exact_duplicates']:,}")
    for w in report["warnings"][:8]:
        if w["level"] == "error":
            st.error(w["message"])
        elif w["level"] == "warning":
            st.warning(w["message"])
        else:
            st.caption(f"ℹ️ {w['message']}")

    st.markdown("**Detailed Column Profile**")
    prof_df = pd.DataFrame(report["column_profiles"]).copy()
    for col in ("min", "max"):
        if col in prof_df.columns:
            prof_df[col] = prof_df[col].apply(lambda v: "" if v is None else str(v))
    st.dataframe(prof_df, use_container_width=True, hide_index=True)


def render_data_integration(config: Dict[str, Any]) -> None:
    _page_header(
        "Universal Data Integration Engine",
        "Upload any company's CSV or Excel datasets. SmartStock AI automatically detects schemas, flags uncertain mappings, validates quality, and merges compatible tables.",
    )

    tab_upload, tab_local = st.tabs(["Upload Custom CSV / Excel", "Load Project Folder Datasets"])

    with tab_upload:
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            sales_file = st.file_uploader("Upload Sales / Demand Dataset (CSV or Excel)", type=["csv", "xlsx", "xls"], key="up_sales")
            if sales_file is not None:
                try:
                    sheet = None
                    if sales_file.name.lower().endswith((".xlsx", ".xls")):
                        sheets = get_excel_sheet_names(sales_file)
                        sheet = st.selectbox("Sales Excel Sheet", sheets, key="sales_sheet")
                    df_s, meta_s = load_dataset(sales_file, filename=sales_file.name, sheet_name=sheet)
                    save_uploaded_file(sales_file)
                    file_sig = f"up:{meta_s['filename']}:{meta_s['rows']}:{sheet}"
                    if st.session_state.get("staging_sales_sig") != file_sig:
                        st.session_state["staging_sales_df"] = df_s
                        st.session_state["staging_sales_name"] = meta_s["filename"]
                        st.session_state["staging_sales_schema"] = detect_schema(df_s, target_role="sales")
                        st.session_state["staging_sales_sig"] = file_sig
                        st.session_state["staging_sales_ver"] = st.session_state.get("staging_sales_ver", 0) + 1
                    st.success(f"Loaded **{meta_s['filename']}** ({meta_s['rows']:,} rows × {meta_s['columns']} cols)")
                except Exception as exc:
                    st.error(f"Error loading sales file: {exc}")

        with col_u2:
            inv_file = st.file_uploader("Upload Inventory Snapshot Dataset (Optional, CSV or Excel)", type=["csv", "xlsx", "xls"], key="up_inv")
            if inv_file is not None:
                try:
                    sheet = None
                    if inv_file.name.lower().endswith((".xlsx", ".xls")):
                        sheets = get_excel_sheet_names(inv_file)
                        sheet = st.selectbox("Inventory Excel Sheet", sheets, key="inv_sheet")
                    df_i, meta_i = load_dataset(inv_file, filename=inv_file.name, sheet_name=sheet)
                    save_uploaded_file(inv_file)
                    file_sig = f"up:{meta_i['filename']}:{meta_i['rows']}:{sheet}"
                    if st.session_state.get("staging_inv_sig") != file_sig:
                        st.session_state["staging_inv_df"] = df_i
                        st.session_state["staging_inv_name"] = meta_i["filename"]
                        st.session_state["staging_inv_schema"] = detect_schema(df_i, target_role="inventory")
                        st.session_state["staging_inv_sig"] = file_sig
                        st.session_state["staging_inv_ver"] = st.session_state.get("staging_inv_ver", 0) + 1
                    st.success(f"Loaded **{meta_i['filename']}** ({meta_i['rows']:,} rows × {meta_i['columns']} cols)")
                except Exception as exc:
                    st.error(f"Error loading inventory file: {exc}")

    with tab_local:
        local_files = discover_local_datasets()
        if not local_files:
            st.info("No CSV/Excel files found in the project root or `data/uploads/`.")
        else:
            st.write("Discovered local datasets (read-only — originals are never modified):")
            names = [p.name for p in local_files]
            c_l1, c_l2 = st.columns(2)
            sel_sales = c_l1.selectbox("Select Sales Dataset", options=["(None)"] + names, index=0)
            sel_inv = c_l2.selectbox("Select Inventory Dataset (Optional)", options=["(None)"] + names, index=0)
            btn_c1, btn_c2 = st.columns(2)
            stage_clicked = btn_c1.button("Load Selected Local Datasets into Staging", use_container_width=True)
            apply_direct_clicked = btn_c2.button("⚡ Load & Apply Directly to Dashboard", type="primary", use_container_width=True)

            if stage_clicked or apply_direct_clicked:
                if sel_sales == "(None)" and sel_inv == "(None)":
                    st.warning("Please select at least one dataset from the dropdowns above first (currently set to `(None)`).")
                else:
                    path_map = {p.name: p for p in local_files}
                    # Explicitly sync staging to the CURRENT dropdown selections (never reuse stale data!)
                    if sel_sales != "(None)":
                        df_s, meta_s = load_dataset(path_map[sel_sales])
                        s_schema = detect_schema(df_s, target_role="sales")
                        st.session_state["staging_sales_df"] = df_s
                        st.session_state["staging_sales_name"] = meta_s["filename"]
                        st.session_state["staging_sales_schema"] = s_schema
                        st.session_state["staging_sales_sig"] = f"local:{meta_s['filename']}:{meta_s['rows']}"
                        st.session_state["staging_sales_ver"] = st.session_state.get("staging_sales_ver", 0) + 1
                    else:
                        for k in ("staging_sales_df", "staging_sales_name", "staging_sales_schema", "staging_sales_sig"):
                            st.session_state.pop(k, None)

                    if sel_inv != "(None)":
                        df_i, meta_i = load_dataset(path_map[sel_inv])
                        i_schema = detect_schema(df_i, target_role="inventory")
                        st.session_state["staging_inv_df"] = df_i
                        st.session_state["staging_inv_name"] = meta_i["filename"]
                        st.session_state["staging_inv_schema"] = i_schema
                        st.session_state["staging_inv_sig"] = f"local:{meta_i['filename']}:{meta_i['rows']}"
                        st.session_state["staging_inv_ver"] = st.session_state.get("staging_inv_ver", 0) + 1
                    else:
                        for k in ("staging_inv_df", "staging_inv_name", "staging_inv_schema", "staging_inv_sig"):
                            st.session_state.pop(k, None)

                    if apply_direct_clicked:
                        try:
                            with st.spinner("Preprocessing selected dataset(s) and updating all dashboard pages..."):
                                s_df = st.session_state.get("staging_sales_df")
                                s_map = st.session_state["staging_sales_schema"]["suggested_mapping"] if s_df is not None else None
                                s_name = st.session_state.get("staging_sales_name") if s_df is not None else None
                                i_df = st.session_state.get("staging_inv_df")
                                i_map = st.session_state["staging_inv_schema"]["suggested_mapping"] if i_df is not None else None
                                i_name = st.session_state.get("staging_inv_name") if i_df is not None else None
                                run_end_to_end_pipeline(
                                    raw_sales=s_df,
                                    sales_mapping=s_map,
                                    sales_filename=s_name,
                                    raw_inv=i_df,
                                    inv_mapping=i_map,
                                    inv_filename=i_name,
                                    config=config,
                                )
                            applied = " and ".join(f"**{n}**" for n in (s_name, i_name) if n)
                            st.session_state["pipeline_success_msg"] = (
                                f"Updated dashboard with {applied}. Pages show every insight supported by the selected dataset(s)."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Pipeline error: {exc}")
                    else:
                        st.info(
                            "Loaded into staging below. **Scroll down and click `🚀 Process & Apply to Dashboard`** "
                            "to update Overview, Demand Forecasting, Inventory Analytics, and Risk Analysis."
                        )

    if st.session_state.get("pipeline_success_msg"):
        st.success(st.session_state.pop("pipeline_success_msg"))

    st.markdown("---")
    staging_sales = st.session_state.get("staging_sales_df")
    staging_inv = st.session_state.get("staging_inv_df")

    sales_mapping: Optional[Dict[str, Optional[str]]] = None
    inv_mapping: Optional[Dict[str, Optional[str]]] = None

    if staging_sales is not None:
        st.markdown(f"### 1. Sales Dataset: `{st.session_state.get('staging_sales_name')}`")
        with st.expander("Preview Raw Sales Data (first 20 rows)", expanded=False):
            st.dataframe(staging_sales.head(20), use_container_width=True)
        sales_mapping = _render_mapping_editor(
            staging_sales,
            st.session_state["staging_sales_schema"],
            domain="sales",
            key_prefix=f"sales_v{st.session_state.get('staging_sales_ver', 0)}",
        )
        with st.expander("Data Quality Report — Sales", expanded=False):
            _render_quality_section(staging_sales, st.session_state.get("staging_sales_name", "Sales"), [])

    if staging_inv is not None:
        st.markdown(f"### 2. Inventory Dataset: `{st.session_state.get('staging_inv_name')}`")
        with st.expander("Preview Raw Inventory Data (first 20 rows)", expanded=False):
            st.dataframe(staging_inv.head(20), use_container_width=True)
        inv_mapping = _render_mapping_editor(
            staging_inv,
            st.session_state["staging_inv_schema"],
            domain="inventory",
            key_prefix=f"inv_v{st.session_state.get('staging_inv_ver', 0)}",
        )
        with st.expander("Data Quality Report — Inventory", expanded=False):
            _render_quality_section(staging_inv, st.session_state.get("staging_inv_name", "Inventory"), [])

    # Join-key compatibility preview when both datasets are staged
    if staging_sales is not None and staging_inv is not None and sales_mapping and inv_mapping:
        st.markdown("### 3. Dataset Merge Compatibility Check")
        ms = apply_column_mapping(staging_sales.head(2000), sales_mapping)
        mi = apply_column_mapping(staging_inv.head(2000), inv_mapping)
        common_keys = find_common_join_keys(ms, mi)
        if common_keys:
            st.dataframe(pd.DataFrame(common_keys), use_container_width=True, hide_index=True)
        else:
            st.error(
                "No compatible common identifier columns detected in preview rows. "
                "Ensure both datasets map matching identifier roles (e.g., `product_id`, `store_id`)."
            )

    if (staging_sales is not None and sales_mapping) or (staging_inv is not None and inv_mapping):
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("🚀 Process & Apply to Dashboard", type="primary", use_container_width=True):
            try:
                with st.spinner("Preprocessing data and updating all supported dashboard pages..."):
                    run_end_to_end_pipeline(
                        raw_sales=staging_sales,
                        sales_mapping=sales_mapping,
                        sales_filename=st.session_state.get("staging_sales_name") if staging_sales is not None else None,
                        raw_inv=staging_inv,
                        inv_mapping=inv_mapping,
                        inv_filename=st.session_state.get("staging_inv_name") if staging_inv is not None else None,
                        config=config,
                    )
                applied = " and ".join(
                    f"**{n}**"
                    for n in (
                        st.session_state.get("sales_filename"),
                        st.session_state.get("inv_filename"),
                    )
                    if n
                )
                st.session_state["pipeline_success_msg"] = (
                    f"Pipeline complete for {applied}! All pages now reflect the selected dataset(s)."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")


# ---------------------------------------------------------------------------
# PAGE F: EXPORT REPORTS
# ---------------------------------------------------------------------------
def _export_card_html(badge: str, badge_color: str, title: str, desc: str, meta: str) -> str:
    return (
        f'<div class="ss-export-card" style="border-top: 3px solid {badge_color};">'
        f'<span class="ss-kpi-pill" style="background:{badge_color}1A; color:{badge_color}; margin-bottom:0;">{badge}</span>'
        f'<div class="ss-export-title">{title}</div>'
        f'<div class="ss-export-desc">{desc}</div>'
        f'<div class="ss-export-meta">{meta}</div>'
        f"</div>"
    )


def _fmt_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def render_export_reports(config: Dict[str, Any]) -> None:
    _page_header(
        "Export Analytical Reports",
        "Preview and download presentation-ready CSV, JSON, and Markdown deliverables generated from your active datasets.",
    )
    has_sales = _has_sales()
    has_inv = _has_inv()
    if not has_sales and not has_inv:
        _require_dataset_banner("Sales or Inventory", "report exports")
        return

    if not has_sales and has_inv:
        inv_snap: pd.DataFrame = st.session_state["inv_snapshot"]
        inv_bytes = inv_snap.to_csv(index=False).encode("utf-8")
        s1, s2, s3 = st.columns(3)
        s1.markdown(_kpi_card("Products Ready", format_number(len(inv_snap)), "Inventory-only mode", "#4F46E5"), unsafe_allow_html=True)
        s2.markdown(_kpi_card("Export Size", _fmt_bytes(len(inv_bytes)), f"{len(inv_snap.columns)} columns", "#0EA5E9"), unsafe_allow_html=True)
        s3.markdown(_kpi_card("Forecast & Risk Exports", "Unavailable", "Upload Sales dataset", "#64748B"), unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown(
            _export_card_html(
                "CSV · READY",
                "#16A34A",
                "Current Inventory Snapshot",
                "Active deduplicated stock levels, zero/negative location counts, and available valuation metrics.",
                f"{len(inv_snap):,} rows · {len(inv_snap.columns)} columns · {_fmt_bytes(len(inv_bytes))}",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Inventory Snapshot CSV",
            data=inv_bytes,
            file_name="smartstock_inventory_snapshot.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
        with st.expander("Preview Snapshot Data (first 25 rows)", expanded=True):
            st.dataframe(inv_snap.head(25), use_container_width=True, hide_index=True)
        return

    rec_df: pd.DataFrame = st.session_state["rec_table"]
    sales_df: pd.DataFrame = st.session_state["clean_sales"]
    portfolio_ml: Dict[str, Any] = st.session_state.get("portfolio_ml", {})
    kpis = summarize_portfolio_kpis(rec_df, sales_df)

    # Precompute payloads once for accurate live file sizes & previews
    fc_cols = [
        c for c in ("product_id", "category", "division", "total_units_sold", "units_last_30d",
                    "demand_trend_pct", "forecast_7d", "forecast_15d", "forecast_30d",
                    "forecast_method", "model_rmse", "model_mae")
        if c in rec_df.columns
    ]
    fc_df = rec_df[fc_cols]
    fc_bytes = fc_df.to_csv(index=False).encode("utf-8")

    risk_cols = [
        c for c in ("product_id", "category", "current_stock", "forecast_30d",
                    "days_of_supply", "risk_level", "risk_score", "risk_reasons")
        if c in rec_df.columns
    ]
    risk_df = rec_df[risk_cols].sort_values("risk_score", ascending=False, na_position="last") if "risk_score" in rec_df.columns else rec_df[risk_cols]
    risk_bytes = risk_df.to_csv(index=False).encode("utf-8")

    rec_bytes = rec_df.to_csv(index=False).encode("utf-8")

    report_payload = {
        "generated_at": datetime.now().isoformat(),
        "sales_dataset": st.session_state.get("sales_filename"),
        "inventory_dataset": st.session_state.get("inv_filename"),
        "kpis": kpis,
        "portfolio_ml_best_model": portfolio_ml.get("best_model"),
        "portfolio_ml_metrics": portfolio_ml.get("metrics"),
        "unavailable_fields": st.session_state.get("inv_analysis", {}).get("unavailable_fields", []),
        "planning_parameters": config,
    }
    json_bytes = json.dumps(report_payload, indent=2, default=str).encode("utf-8")

    md_report = f"""# SmartStock AI — Executive Inventory Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Source Datasets
- **Sales:** `{st.session_state.get('sales_filename')}`
- **Inventory:** `{st.session_state.get('inv_filename') or 'Not provided'}`

## Portfolio Key Metrics
- **Products Analyzed:** {kpis['total_products']:,}
- **Total Historical Sales:** {kpis['total_hist_sales']:,.0f} units
- **7-Day / 15-Day / 30-Day Forecast:** {kpis['forecast_7d']:,.1f} / {kpis['forecast_15d']:,.1f} / {kpis['forecast_30d']:,.1f} units
- **Stockout Risk Breakdown:** {kpis['high_risk_count']:,} High · {kpis['medium_risk_count']:,} Medium · {kpis['low_risk_count']:,} Low

## Model Performance (Chronological Holdout)
- **Best Model:** `{portfolio_ml.get('best_model', 'N/A')}`
- **Metrics:** `{json.dumps(portfolio_ml.get('metrics', {}))}`

## Data Transparency
- **Unavailable fields (not fabricated):** {', '.join(st.session_state.get('inv_analysis', {}).get('unavailable_fields', [])) or 'None'}
- **Stockout risk methodology:** Transparent rule-based scoring (no ground-truth stockout labels in dataset)
"""
    md_bytes = md_report.encode("utf-8")

    # Top Summary Strip
    total_kb = _fmt_bytes(len(fc_bytes) + len(risk_bytes) + len(rec_bytes) + len(json_bytes) + len(md_bytes))
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(_kpi_card("Products Included", format_number(kpis["total_products"]), "Across all CSV exports", "#4F46E5"), unsafe_allow_html=True)
    s2.markdown(_kpi_card("Reports Ready", "5 files", "3 CSV · 1 JSON · 1 Markdown", "#16A34A"), unsafe_allow_html=True)
    s3.markdown(_kpi_card("Total Package Size", total_kb, "Instant browser download", "#0EA5E9"), unsafe_allow_html=True)
    s4.markdown(_kpi_card("Active Model", str(portfolio_ml.get("best_model", "Baseline")), f"High-Risk: {format_number(kpis['high_risk_count'])} SKUs", "#475569"), unsafe_allow_html=True)

    _section_header("DOWNLOAD CENTER", "Select a Deliverable")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            _export_card_html(
                "CSV · FORECASTS",
                "#4F46E5",
                "Demand Forecasts",
                "Product-level 7, 15, and 30-day forecasted demand with trend percentage, forecast method, MAE, and RMSE.",
                f"{len(fc_df):,} rows · {len(fc_df.columns)} columns · {_fmt_bytes(len(fc_bytes))}",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Demand Forecasts (CSV)",
            data=fc_bytes,
            file_name="smartstock_demand_forecasts.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown(
            _export_card_html(
                "CSV · RISK",
                "#DC2626",
                "Stockout Risk Report",
                "Sorted from highest to lowest risk score with days of supply and transparent human-readable classification reasons.",
                f"{len(risk_df):,} rows · {len(risk_df.columns)} columns · {_fmt_bytes(len(risk_bytes))}",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Risk Analysis (CSV)",
            data=risk_bytes,
            file_name="smartstock_risk_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with c2:
        st.markdown(
            _export_card_html(
                "CSV · FULL DATASET",
                "#16A34A",
                "Inventory & Reorder Recommendations",
                "Complete master table combining historical sales, forecasts, current stock, risk level, target stock, and reorder quantities.",
                f"{len(rec_df):,} rows · {len(rec_df.columns)} columns · {_fmt_bytes(len(rec_bytes))}",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Reorder Recommendations (CSV)",
            data=rec_bytes,
            file_name="smartstock_inventory_recommendations.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown(
            _export_card_html(
                "EXECUTIVE SUMMARY",
                "#0EA5E9",
                "Executive Report (JSON & Markdown)",
                "Portable summary of KPIs, active datasets, planning parameters, model accuracy metrics, and data transparency notes.",
                f"JSON: {_fmt_bytes(len(json_bytes))} · Markdown: {_fmt_bytes(len(md_bytes))}",
            ),
            unsafe_allow_html=True,
        )
        b_l, b_r = st.columns(2)
        b_l.download_button(
            "Download JSON",
            data=json_bytes,
            file_name="smartstock_executive_report.json",
            mime="application/json",
            use_container_width=True,
        )
        b_r.download_button(
            "Download Markdown",
            data=md_bytes,
            file_name="smartstock_executive_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    # Interactive Live Preview Section
    _section_header("LIVE PREVIEW", "Inspect Before You Download")
    pt1, pt2, pt3, pt4 = st.tabs([
        "Demand Forecasts",
        "Stockout Risk Report",
        "Reorder Recommendations",
        "Executive Summary",
    ])
    with pt1:
        st.dataframe(fc_df.head(25), use_container_width=True, hide_index=True)
    with pt2:
        st.dataframe(
            risk_df.head(25),
            use_container_width=True,
            hide_index=True,
            column_config={
                "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%.0f")
            } if "risk_score" in risk_df.columns else None,
        )
    with pt3:
        st.dataframe(rec_df.head(25), use_container_width=True, hide_index=True)
    with pt4:
        st.markdown(md_report)
