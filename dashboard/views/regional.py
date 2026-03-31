"""
Tab 2 — Analyse régionale : comparaisons et séries temporelles.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PLOTLY_THEME = "plotly_white"
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]
SEASON_FR = {"winter": "Hiver", "spring": "Printemps", "summer": "Été", "autumn": "Automne"}
SEASON_COLORS = {"winter": "#4A90D9", "spring": "#27AE60", "summer": "#F39C12", "autumn": "#E67E22"}


def _multi_region_line(df: pd.DataFrame):
    if df["region"].nunique() == 0:
        st.info("Aucune région sélectionnée.")
        return

    fig = go.Figure()
    color_seq = px.colors.qualitative.Plotly
    regions = sorted(df["region"].unique())

    for i, region in enumerate(regions):
        sub = df[df["region"] == region].sort_values("year_month_dt")
        fig.add_trace(go.Scatter(
            x=sub["year_month_dt"],
            y=sub["regularity_pct"],
            mode="lines",
            name=region,
            line=dict(color=color_seq[i % len(color_seq)], width=1.8),
            hovertemplate=f"<b>{region}</b><br>%{{x|%b %Y}}<br>Régularité: %{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        template=PLOTLY_THEME,
        title="Régularité par région au fil du temps",
        xaxis_title=None,
        yaxis_title="Régularité (%)",
        yaxis=dict(range=[72, 100]),
        legend=dict(
            orientation="v",
            x=1.01, y=1,
            font=dict(size=10),
        ),
        height=420,
        margin=dict(t=50, r=180),
    )
    st.plotly_chart(fig, width="stretch")


def _season_boxplots(df: pd.DataFrame):
    fig = go.Figure()
    for season in SEASON_ORDER:
        sub = df[df["feat_season"] == season]["regularity_pct"].dropna()
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            y=sub,
            name=SEASON_FR[season],
            marker_color=SEASON_COLORS[season],
            boxmean="sd",
            hovertemplate=f"<b>{SEASON_FR[season]}</b><br>%{{y:.1f}}%<extra></extra>",
        ))
    fig.update_layout(
        template=PLOTLY_THEME,
        title="Distribution de la régularité par saison",
        yaxis_title="Régularité (%)",
        xaxis_title=None,
        height=360,
        showlegend=False,
        margin=dict(t=50),
    )
    st.plotly_chart(fig, width="stretch")


def _yoy_fan_and_breakdown(df: pd.DataFrame):
    col_left, col_right = st.columns(2)

    with col_left:
        regions_available = sorted(df["region"].unique())
        if not regions_available:
            st.info("Aucune région disponible.")
            return

        selected_region = st.selectbox(
            "Région (comparaison annuelle)",
            regions_available,
            key="yoy_region",
        )
        sub = df[df["region"] == selected_region].copy()
        years = sorted(sub["feat_year"].unique())
        color_seq = px.colors.sequential.Plasma_r

        fig = go.Figure()
        for j, year in enumerate(years):
            yr_data = sub[sub["feat_year"] == year].sort_values("feat_month")
            if yr_data.empty:
                continue
            fig.add_trace(go.Scatter(
                x=yr_data["feat_month"],
                y=yr_data["regularity_pct"],
                mode="lines+markers",
                name=str(year),
                line=dict(color=color_seq[j % len(color_seq)], width=1.5),
                marker=dict(size=4),
                hovertemplate=f"{year} — mois %{{x}}<br><b>%{{y:.1f}}%</b><extra></extra>",
            ))
        fig.update_layout(
            template=PLOTLY_THEME,
            title=f"Saisonnalité année par année — {selected_region}",
            xaxis=dict(
                tickmode="array",
                tickvals=list(range(1, 13)),
                ticktext=["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"],
                title=None,
            ),
            yaxis_title="Régularité (%)",
            yaxis=dict(range=[72, 100]),
            legend=dict(font=dict(size=9), orientation="v", x=1.01),
            height=380,
            margin=dict(t=50, r=120),
        )
        st.plotly_chart(fig, width="stretch")

    with col_right:
        monthly_agg = (
            df.groupby("year_month_dt")
            .agg(
                planned=("trains_planned", "sum"),
                cancelled=("trains_cancelled", "sum"),
                late=("trains_late", "sum"),
            )
            .reset_index()
            .sort_values("year_month_dt")
        )
        monthly_agg["cancel_pct"] = monthly_agg["cancelled"] / monthly_agg["planned"] * 100
        monthly_agg["late_pct"] = monthly_agg["late"] / monthly_agg["planned"] * 100

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=monthly_agg["year_month_dt"],
            y=monthly_agg["cancel_pct"],
            name="Annulés",
            marker_color="#CE1126",
            hovertemplate="%{x|%b %Y}<br>Annulés: <b>%{y:.2f}%</b><extra></extra>",
        ))
        fig2.add_trace(go.Bar(
            x=monthly_agg["year_month_dt"],
            y=monthly_agg["late_pct"],
            name="En retard",
            marker_color="#F39C12",
            hovertemplate="%{x|%b %Y}<br>Retards: <b>%{y:.2f}%</b><extra></extra>",
        ))
        fig2.update_layout(
            template=PLOTLY_THEME,
            title="Annulations et retards (% trains programmés)",
            barmode="stack",
            xaxis_title=None,
            yaxis_title="% des trains programmés",
            legend=dict(orientation="h", y=-0.15),
            height=380,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig2, width="stretch")


def render(df: pd.DataFrame):
    st.markdown("### 🗺️ Analyse régionale")
    _multi_region_line(df)
    st.divider()
    _season_boxplots(df)
    st.divider()
    _yoy_fan_and_breakdown(df)
