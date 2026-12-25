"""SmartStock AI — Universal AI-Powered Inventory Intelligence Platform."""

from __future__ import annotations

import streamlit as st

from components.dashboard import (
    render_data_integration,
    render_demand_forecasting,
    render_export_reports,
    render_inventory_analytics,
    render_overview,
    render_risk_analysis,
    run_end_to_end_pipeline,
)
from components.sidebar import render_sidebar
from modules.data_ingestion import load_dataset
from modules.schema_detection import detect_schema
from utils.helpers import discover_local_datasets

st.set_page_config(
    page_title="SmartStock AI — Inventory Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Commercial SaaS Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #F1F5F9;
        color: #0F172A;
    }
    .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp .stMarkdown, .stApp [data-testid="stMetricValue"],
    .stApp [data-testid="stMetricLabel"] {
        color: #0F172A;
    }
    .stApp .stCaption, .stApp [data-testid="stCaptionContainer"] {
        color: #475569 !important;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] div[role="radiogroup"] label div {
        color: #0F172A !important;
    }
    div[data-testid="stRadio"] label p {
        color: #1E293B !important;
        font-weight: 500;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary span,
    div[data-testid="stExpander"] summary p {
        color: #0F172A !important;
    }
    div[data-testid="stTabs"] button p {
        color: #334155 !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] p {
        color: #4F46E5 !important;
        font-weight: 600;
    }
    .stApp button[kind="primary"],
    .stApp button[data-testid="stBaseButton-primary"],
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #16A34A !important;
        border-color: #16A34A !important;
        color: #FFFFFF !important;
    }
    .stApp button[kind="primary"] *,
    .stApp button[data-testid="stBaseButton-primary"] *,
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"] * {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    .stApp button[kind="primary"]:hover,
    .stApp button[data-testid="stBaseButton-primary"]:hover,
    .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #15803D !important;
        border-color: #15803D !important;
    }
    .stApp span[data-baseweb="tag"] {
        background-color: #16A34A !important;
        border-color: #16A34A !important;
        color: #FFFFFF !important;
    }
    .stApp span[data-baseweb="tag"] *,
    .stApp span[data-baseweb="tag"] span {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        font-weight: 600 !important;
    }
    .ss-kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 15px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        min-height: 108px;
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    .ss-kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        border-color: #CBD5E1;
    }
    .ss-kpi-card.hero {
        min-height: 120px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
    }
    .ss-kpi-label {
        font-size: 11px;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .ss-kpi-value {
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
        margin-top: 6px;
        letter-spacing: -0.02em;
    }
    .ss-kpi-card.hero .ss-kpi-value {
        font-size: 30px;
        font-weight: 800;
        margin-top: 8px;
    }
    .ss-kpi-sub {
        font-size: 12px;
        color: #64748B;
        margin-top: 4px;
    }
    .ss-kpi-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .ss-section-eyebrow {
        font-size: 11px;
        font-weight: 700;
        color: #4F46E5;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 18px 0 2px 0;
    }
    .ss-section-title {
        font-size: 18px;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 10px 0;
        letter-spacing: -0.015em;
    }
    div[data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 8px 10px 4px 10px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stDataFrame"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .ss-export-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px 20px 14px 20px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 10px;
        min-height: 126px;
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    .ss-export-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        border-color: #CBD5E1;
    }
    .ss-export-title {
        font-size: 16px;
        font-weight: 700;
        color: #0F172A;
        margin: 8px 0 4px 0;
    }
    .ss-export-desc {
        font-size: 13px;
        color: #475569;
        line-height: 1.45;
        margin: 0 0 8px 0;
    }
    .ss-export-meta {
        font-size: 11px;
        font-weight: 600;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _auto_bootstrap_local_datasets(config: dict) -> None:
    """Dynamically discover and load compatible local datasets using the Universal Engine.

    Zero hardcoded filenames or column names: each discovered file is classified
    by `detect_schema()` into sales vs inventory roles.
    """
    if st.session_state.get("_bootstrapped", False):
        return
    st.session_state["_bootstrapped"] = True

    local_files = discover_local_datasets()
    if not local_files:
        return

    sales_candidate = None
    inv_candidate = None

    for path in local_files:
        try:
            sample_df, _ = load_dataset(path, max_rows=2000)
            schema = detect_schema(sample_df)
            role = schema["dataset_role"]["role"]
            if role in ("sales", "combined") and sales_candidate is None:
                sales_candidate = (path, schema)
            elif role == "inventory" and inv_candidate is None:
                inv_candidate = (path, schema)
        except Exception:
            continue

    if sales_candidate is None:
        return

    with st.spinner("Initializing SmartStock AI with discovered project datasets..."):
        try:
            s_path, _ = sales_candidate
            raw_sales, s_meta = load_dataset(s_path)
            s_schema = detect_schema(raw_sales, target_role="sales")
            st.session_state["staging_sales_df"] = raw_sales
            st.session_state["staging_sales_name"] = s_meta["filename"]
            st.session_state["staging_sales_schema"] = s_schema

            raw_inv = None
            i_meta_name = None
            i_mapping = None
            if inv_candidate is not None:
                i_path, _ = inv_candidate
                raw_inv, i_meta = load_dataset(i_path)
                i_schema = detect_schema(raw_inv, target_role="inventory")
                i_meta_name = i_meta["filename"]
                i_mapping = i_schema["suggested_mapping"]
                st.session_state["staging_inv_df"] = raw_inv
                st.session_state["staging_inv_name"] = i_meta_name
                st.session_state["staging_inv_schema"] = i_schema

            run_end_to_end_pipeline(
                raw_sales=raw_sales,
                sales_mapping=s_schema["suggested_mapping"],
                sales_filename=s_meta["filename"],
                raw_inv=raw_inv,
                inv_mapping=i_mapping,
                inv_filename=i_meta_name,
                config=config,
            )
        except Exception as exc:
            st.warning(f"Auto-load skipped: {exc}. Use **Data Integration** to map files manually.")


def main() -> None:
    config = render_sidebar()
    _auto_bootstrap_local_datasets(config)

    page = config["page"]
    if page == "Overview":
        render_overview(config)
    elif page == "Demand Forecasting":
        render_demand_forecasting(config)
    elif page == "Inventory Analytics":
        render_inventory_analytics(config)
    elif page == "Risk Analysis":
        render_risk_analysis(config)
    elif page == "Data Integration":
        render_data_integration(config)
    elif page == "Export Reports":
        render_export_reports(config)


if __name__ == "__main__":
    main()
