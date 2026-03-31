"""
Tab 1 — Vue d'ensemble : KPIs nationaux + tendances.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from dashboard.data_loader import DISRUPTION_EVENTS

PLOTLY_THEME = "plotly_white"
SNCF_RED = "#CE1126"
SNCF_GRAY = "#6C757D"


def _kpi_row(df: pd.DataFrame, df_prev: pd.DataFrame | None):
    cols = st.columns(5)

    avg_reg = df["regularity_pct"].mean()
    prev_avg = df_prev["regularity_pct"].mean() if df_prev is not None else None
    delta_reg = f"{avg_reg - prev_avg:+.1f}%" if prev_avg else None

    total_planned = int(df["trains_planned"].sum())
    total_cancelled = int(df["trains_cancelled"].sum())
    cancel_pct = total_cancelled / total_planned * 100 if total_planned else 0

    total_late = int(df["trains_late"].sum())
    late_pct = total_late / df["trains_operated"].sum() * 100 if df["trains_operated"].sum() else 0

    worst = df.groupby("region")["regularity_pct"].mean().idxmin()
    worst_val = df.groupby("region")["regularity_pct"].mean().min()

    best = df.groupby("region")["regularity_pct"].mean().idxmax()
    best_val = df.groupby("region")["regularity_pct"].mean().max()

    with cols[0]:
        st.metric("Régularité moyenne", f"{avg_reg:.1f}%", delta=delta_reg)
    with cols[1]:
        st.metric("Trains programmés", f"{total_planned:,}".replace(",", "\u202f"))
    with cols[2]:
        st.metric("Taux d'annulation", f"{cancel_pct:.2f}%",
                  delta=f"{total_cancelled:,} trains".replace(",", "\u202f"),
                  delta_color="off")
    with cols[3]:
        st.metric("Région la moins fiable", worst, delta=f"{worst_val:.1f}%", delta_color="inverse")
    with cols[4]:
        st.metric("Région la plus fiable", best, delta=f"{best_val:.1f}%", delta_color="normal")


def _national_trend(df: pd.DataFrame):
    monthly = (
        df.groupby("year_month_dt")
        .agg(mean_reg=("regularity_pct", "mean"), std_reg=("regularity_pct", "std"))
        .reset_index()
    )

    fig = go.Figure()

    # Confidence band (±1 std across regions)
    fig.add_trace(go.Scatter(
        x=pd.concat([monthly["year_month_dt"], monthly["year_month_dt"][::-1]]),
        y=pd.concat([
            monthly["mean_reg"] + monthly["std_reg"],
            (monthly["mean_reg"] - monthly["std_reg"])[::-1],
        ]),
        fill="toself",
        fillcolor="rgba(206,17,38,0.1)",
        line=dict(color="rgba(255,255,255,0)"),
        name="±1 écart-type",
        hoverinfo="skip",
    ))

    # Mean line
    fig.add_trace(go.Scatter(
        x=monthly["year_month_dt"],
        y=monthly["mean_reg"],
        mode="lines",
        line=dict(color=SNCF_RED, width=2.5),
        name="Régularité nationale",
        hovertemplate="%{x|%b %Y}<br><b>%{y:.1f}%</b><extra></extra>",
    ))

    # Disruption annotations
    for ev in DISRUPTION_EVENTS:
        ev_dt = pd.to_datetime(ev["date"])
        if monthly["year_month_dt"].min() <= ev_dt <= monthly["year_month_dt"].max():
            fig.add_vline(
                x=ev_dt.timestamp() * 1000,
                line_dash="dot",
                line_color=ev["color"],
                opacity=0.6,
                annotation_text=ev["label"],
                annotation_position="top",
                annotation_font_size=10,
            )

    fig.update_layout(
        template=PLOTLY_THEME,
        title="Évolution de la régularité nationale",
        xaxis_title=None,
        yaxis_title="Régularité (%)",
        yaxis=dict(range=[75, 100]),
        legend=dict(orientation="h", y=-0.15),
        height=380,
        margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig, width="stretch")


def _heatmap_and_cancellations(df: pd.DataFrame):
    col_left, col_right = st.columns(2)

    with col_left:
        pivot = df.pivot_table(
            values="regularity_pct",
            index="region",
            columns="feat_year",
            aggfunc="mean",
        )
        fig = go.Figure(go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="RdYlGn",
            zmin=80,
            zmax=97,
            colorbar=dict(title="Régularité %", thickness=12),
            hovertemplate="Région: %{y}<br>Année: %{x}<br>Régularité: %{z:.1f}%<extra></extra>",
        ))
        fig.update_layout(
            template=PLOTLY_THEME,
            title="Régularité par région × année",
            xaxis_title=None,
            yaxis_title=None,
            height=520,
            margin=dict(t=50, b=10, l=160),
            yaxis=dict(tickfont=dict(size=10)),
        )
        st.plotly_chart(fig, width="stretch")

    with col_right:
        cancel_by_region = (
            df.groupby("region")
            .apply(lambda g: g["trains_cancelled"].sum() / g["trains_planned"].sum() * 100, include_groups=False)
            .sort_values(ascending=True)
            .reset_index()
        )
        cancel_by_region.columns = ["region", "cancel_pct"]
        colors = [
            SNCF_RED if v > 2 else "#F39C12" if v > 1 else "#27AE60"
            for v in cancel_by_region["cancel_pct"]
        ]
        fig2 = go.Figure(go.Bar(
            x=cancel_by_region["cancel_pct"],
            y=cancel_by_region["region"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br><b>%{x:.2f}%</b><extra></extra>",
        ))
        fig2.update_layout(
            template=PLOTLY_THEME,
            title="Taux d'annulation par région",
            xaxis_title="Taux d'annulation (%)",
            yaxis_title=None,
            height=520,
            margin=dict(t=50, b=10, l=160),
            yaxis=dict(tickfont=dict(size=10)),
        )
        st.plotly_chart(fig2, width="stretch")


def render(df: pd.DataFrame, df_prev: pd.DataFrame | None = None):
    st.markdown("### 📊 Vue d'ensemble nationale")
    _kpi_row(df, df_prev)
    st.divider()
    _national_trend(df)
    st.divider()
    _heatmap_and_cancellations(df)
