"""Reusable Plotly Visualizations with Consistent SaaS Styling."""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "primary": "#4F46E5",      # Indigo 600
    "secondary": "#0EA5E9",    # Sky 500
    "accent": "#8B5CF6",       # Violet 500
    "success": "#10B981",      # Emerald 500
    "warning": "#F59E0B",      # Amber 500
    "danger": "#EF4444",       # Rose/Red 500
    "muted": "#94A3B8",        # Slate 400
    "text": "#0F172A",         # Slate 900
    "grid": "#E2E8F0",         # Slate 200
}

RISK_COLORS = {
    "High Risk": PALETTE["danger"],
    "Medium Risk": PALETTE["warning"],
    "Low Risk": PALETTE["success"],
    "Unavailable": PALETTE["muted"],
}


def _apply_base_layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=PALETTE["text"], family="Inter, sans-serif"),
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
        ),
        height=height,
        margin=dict(l=16, r=16, t=56, b=72),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,1)",
        font=dict(color=PALETTE["text"], family="Inter, sans-serif", size=12),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color=PALETTE["text"]),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["grid"], tickfont=dict(color="#475569"))
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"], tickfont=dict(color="#475569"))
    return fig


def plot_history_and_forecast(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    model_name: str,
    title: str = "Historical Demand vs Future Forecast",
    tail_days: int = 90,
) -> go.Figure:
    """Plot actual historical demand and future forecast with clear separation."""
    hist = history_df.sort_values("date").tail(tail_days).copy()
    fc = forecast_df.sort_values("date").copy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["date"],
        y=hist["actual"],
        mode="lines",
        name="Actual Historical Demand",
        line=dict(color=PALETTE["primary"], width=2.2),
        hovertemplate="%{x|%Y-%m-%d}<br>Actual: %{y:,.1f} units<extra></extra>",
    ))

    # Connect last actual point to first forecast point visually
    if not hist.empty and not fc.empty:
        bridge_x = [hist["date"].iloc[-1]] + list(fc["date"])
        bridge_y = [hist["actual"].iloc[-1]] + list(fc["predicted_demand"])
        fig.add_trace(go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Forecast ({model_name})",
            line=dict(color=PALETTE["secondary"], width=2.4, dash="dash"),
            marker=dict(size=4),
            hovertemplate="%{x|%Y-%m-%d}<br>Forecast: %{y:,.1f} units<extra></extra>",
        ))

        split_dt = hist["date"].iloc[-1]
        fig.add_vrect(
            x0=split_dt,
            x1=fc["date"].iloc[-1],
            fillcolor="rgba(14, 165, 233, 0.08)",
            layer="below",
            line_width=0,
        )
        fig.add_vline(x=split_dt, line_dash="dot", line_color=PALETTE["muted"], line_width=1.5)
        fig.add_annotation(
            x=split_dt,
            y=1.0,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=10, color="#64748B"),
        )

    fig = _apply_base_layout(fig, title=title, height=390)
    fig.update_yaxes(title_text="Units")
    return fig


def plot_actual_vs_predicted(
    test_preds_df: pd.DataFrame,
    title: str = "Chronological Holdout: Actual vs Predicted",
) -> go.Figure:
    """Compare actual test-period demand against Linear Regression and Random Forest."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=test_preds_df["date"],
        y=test_preds_df["actual"],
        mode="lines+markers",
        name="Actual",
        line=dict(color=PALETTE["text"], width=2.4),
        marker=dict(size=5),
    ))
    if "Random Forest" in test_preds_df.columns:
        fig.add_trace(go.Scatter(
            x=test_preds_df["date"],
            y=test_preds_df["Random Forest"],
            mode="lines",
            name="Random Forest",
            line=dict(color=PALETTE["primary"], width=2.0, dash="dash"),
        ))
    if "Linear Regression" in test_preds_df.columns:
        fig.add_trace(go.Scatter(
            x=test_preds_df["date"],
            y=test_preds_df["Linear Regression"],
            mode="lines",
            name="Linear Regression",
            line=dict(color=PALETTE["warning"], width=1.8, dash="dot"),
        ))
    fig = _apply_base_layout(fig, title=title, height=350)
    fig.update_yaxes(title_text="Units")
    return fig


def plot_feature_importance(feature_importance: list, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    df = pd.DataFrame(feature_importance).head(top_n).sort_values("importance", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["importance"],
        y=df["feature"],
        orientation="h",
        marker_color=PALETTE["primary"],
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig = _apply_base_layout(fig, title="Top Predictive Features (Random Forest)", height=340)
    fig.update_xaxes(title_text="Relative Importance", showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(hovermode="closest")
    return fig


def plot_risk_distribution(rec_df: pd.DataFrame) -> go.Figure:
    """Donut chart of stockout risk classification counts."""
    counts = rec_df["risk_level"].value_counts().reset_index()
    counts.columns = ["risk_level", "count"]
    colors = [RISK_COLORS.get(r, PALETTE["muted"]) for r in counts["risk_level"]]

    fig = go.Figure(go.Pie(
        labels=counts["risk_level"],
        values=counts["count"],
        hole=0.56,
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
        textinfo="percent",
        textposition="inside",
        insidetextorientation="horizontal",
        insidetextfont=dict(size=12, color="#FFFFFF"),
        hovertemplate="%{label}: %{value:,} products (%{percent})<extra></extra>",
        sort=False,
    ))
    fig.update_layout(
        title=dict(text="Stockout Risk Distribution", font=dict(size=15, color=PALETTE["text"]), x=0.01),
        height=390,
        margin=dict(l=16, r=16, t=48, b=72),
        paper_bgcolor="rgba(0,0,0,0)",
        uniformtext_minsize=10,
        uniformtext_mode="hide",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color=PALETTE["text"]),
            itemclick="toggleothers",
        ),
    )
    return fig


def plot_trend_breakdown(rec_df: pd.DataFrame) -> go.Figure:
    """Bar chart of product demand trend categories."""
    counts = rec_df["trend_label"].value_counts().reset_index()
    counts.columns = ["trend_label", "count"]
    color_map = {
        "Increasing Demand": PALETTE["success"],
        "Stable Demand": PALETTE["secondary"],
        "Declining Demand": PALETTE["danger"],
        "New / Emerging Demand": PALETTE["accent"],
        "Inactive / No Recent Sales": PALETTE["muted"],
    }
    fig = go.Figure(go.Bar(
        x=counts["trend_label"],
        y=counts["count"],
        marker_color=[color_map.get(t, PALETTE["primary"]) for t in counts["trend_label"]],
        text=counts["count"],
        textposition="outside",
        hovertemplate="%{x}: %{y:,} products<extra></extra>",
    ))
    fig = _apply_base_layout(fig, title="Demand Trend Breakdown", height=340)
    fig.update_yaxes(title_text="Products")
    fig.update_layout(hovermode="closest")
    return fig


def plot_stock_vs_forecast_scatter(rec_df: pd.DataFrame, max_points: int = 500) -> go.Figure:
    """Scatter plot comparing Current Stock vs 30-Day Forecasted Demand colored by risk."""
    sub = rec_df.dropna(subset=["current_stock", "forecast_30d"]).copy()
    sub = sub.sort_values("forecast_30d", ascending=False).head(max_points)

    fig = px.scatter(
        sub,
        x="forecast_30d",
        y="current_stock",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        hover_data={
            "product_id": True,
            "current_stock": ":,.0f",
            "forecast_30d": ":,.1f",
            "days_of_supply": ":,.1f",
        },
        labels={
            "forecast_30d": "30-Day Forecasted Demand (units)",
            "current_stock": "Current Stock on Hand (units)",
            "risk_level": "Risk Level",
        },
    )
    max_val = max(
        float(sub["forecast_30d"].max()) if not sub.empty else 10,
        float(sub["current_stock"].max()) if not sub.empty else 10,
    )
    # 1:1 coverage reference line
    fig.add_trace(go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode="lines",
        name="1x 30-Day Coverage Line",
        line=dict(color=PALETTE["muted"], dash="dash", width=1.2),
        hoverinfo="skip",
    ))
    fig = _apply_base_layout(fig, title="Current Stock vs 30-Day Forecast (Top Products)", height=400)
    fig.update_layout(hovermode="closest")
    return fig


def plot_category_bar(sales_df: pd.DataFrame, group_col: str = "category", metric_col: str = "quantity", top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top categories/divisions by historical demand."""
    if group_col not in sales_df.columns or metric_col not in sales_df.columns:
        return go.Figure()
    agg = (
        sales_df.groupby(group_col, as_index=False)[metric_col]
        .sum()
        .sort_values(metric_col, ascending=False)
        .head(top_n)
        .sort_values(metric_col, ascending=True)
    )
    fig = go.Figure(go.Bar(
        x=agg[metric_col],
        y=agg[group_col],
        orientation="h",
        marker_color=PALETTE["secondary"],
        hovertemplate="%{y}: %{x:,.0f}<extra></extra>",
    ))
    label = "Units Sold" if metric_col == "quantity" else metric_col.replace("_", " ").title()
    fig = _apply_base_layout(fig, title=f"Top {group_col.replace('_', ' ').title()} by {label}", height=360)
    fig.update_xaxes(title_text=label, showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(hovermode="closest")
    return fig
