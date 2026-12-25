"""Sidebar Navigation & Global Configuration Controls."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

PAGES = [
    "Overview",
    "Demand Forecasting",
    "Inventory Analytics",
    "Risk Analysis",
    "Data Integration",
    "Export Reports",
]


def render_sidebar() -> Dict[str, Any]:
    """Render SaaS sidebar with page navigation, status badges, and planning parameters."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 14px;">
                <div style="font-size: 20px; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">
                    SmartStock <span style="color:#4F46E5;">AI</span>
                </div>
                <div style="font-size: 11px; color: #64748B; margin-top: 2px;">
                    Universal Inventory Intelligence
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=PAGES,
            index=PAGES.index(st.session_state.get("current_page", "Overview")),
            label_visibility="collapsed",
        )
        st.session_state["current_page"] = page

        st.markdown("---")
        st.markdown("#### Active Data Status")
        sales_ok = st.session_state.get("clean_sales") is not None and not st.session_state["clean_sales"].empty
        inv_ok = st.session_state.get("inv_snapshot") is not None and not st.session_state["inv_snapshot"].empty

        st.markdown(
            f"{'🟢' if sales_ok else '⚪'} **Sales Data:** "
            f"{st.session_state.get('sales_filename', 'Not loaded') if sales_ok else 'Not loaded'}"
        )
        st.markdown(
            f"{'🟢' if inv_ok else '⚪'} **Inventory Data:** "
            f"{st.session_state.get('inv_filename', 'Not loaded') if inv_ok else 'Optional / Not loaded'}"
        )

        st.markdown("---")
        with st.expander("⚙️ Planning Parameters", expanded=False):
            planning_horizon = st.selectbox("Reorder Horizon (days)", [7, 15, 30, 45, 60], index=2)
            safety_buffer_pct = st.slider("Safety Buffer (%)", min_value=0, max_value=50, value=15, step=5)
            high_risk_days = st.number_input("High Risk Threshold (days)", min_value=1, max_value=60, value=10)
            med_risk_days = st.number_input("Medium Risk Threshold (days)", min_value=2, max_value=90, value=21)
            return_mode = st.selectbox(
                "Return Handling",
                ["gross_only", "net"],
                format_func=lambda x: "Gross Demand (exclude returns)" if x == "gross_only" else "Net Demand (subtract returns)",
                index=0,
            )

        st.markdown(
            """
            <div style="font-size: 11px; color: #94A3B8; margin-top: 20px; line-height: 1.4;">
                Built with Python · Pandas · Scikit-learn · Plotly · Streamlit
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "page": page,
        "planning_horizon": int(planning_horizon),
        "safety_buffer_pct": float(safety_buffer_pct),
        "high_risk_days": float(high_risk_days),
        "med_risk_days": float(med_risk_days),
        "return_mode": return_mode,
    }
