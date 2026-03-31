"""
Tab 3 — Impact météo : corrélations et événements extrêmes.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

PLOTLY_THEME = "plotly_white"
SNCF_RED = "#CE1126"

WEATHER_VARS = {
    "temp_mean_c":         "Température moyenne (°C)",
    "temp_min_c":          "Température minimale (°C)",
    "temp_max_c":          "Température maximale (°C)",
    "precip_total_mm":     "Précipitations totales (mm)",
    "snowfall_total_cm":   "Chutes de neige (cm)",
    "wind_max_kmh":        "Vent max (km/h)",
    "wind_mean_kmh":       "Vent moyen (km/h)",
    "frost_days":          "Jours de gel",
    "frost_ratio":         "Ratio jours de gel",
    "heatwave_days":       "Jours de canicule",
    "heavy_rain_days":     "Jours pluie intense",
    "snow_days":           "Jours de neige",
}

EXTREME_FLAGS = {
    "feat_has_frost":      "Gel",
    "feat_severe_frost":   "Gel sévère",
    "feat_has_snow":       "Neige",
    "feat_has_heavy_rain": "Pluie intense",
    "feat_has_heatwave":   "Canicule",
}

SEASON_FR = {"winter": "Hiver", "spring": "Printemps", "summer": "Été", "autumn": "Automne"}
SEASON_COLORS = {"winter": "#4A90D9", "spring": "#27AE60", "summer": "#F39C12", "autumn": "#E67E22"}


def _correlation_bar(df: pd.DataFrame):
    target = "regularity_pct"
    weather_df = df[list(WEATHER_VARS.keys()) + [target]].dropna()

    corrs = {
        label: weather_df[col].corr(weather_df[target])
        for col, label in WEATHER_VARS.items()
        if col in weather_df.columns
    }
    corr_series = pd.Series(corrs).sort_values()

    colors = [SNCF_RED if v < 0 else "#27AE60" for v in corr_series.values]

    fig = go.Figure(go.Bar(
        x=corr_series.values,
        y=corr_series.index,
        orientation="h",
        marker_color=colors,
        hovertemplate="%{y}<br>Corrélation: <b>%{x:.3f}</b><extra></extra>",
    ))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(
        template=PLOTLY_THEME,
        title="Corrélation de Pearson avec la régularité",
        xaxis_title="Corrélation (rouge = impact négatif, vert = positif)",
        yaxis_title=None,
        height=400,
        margin=dict(t=50, l=200),
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("ℹ️ Comment lire ce graphique"):
        st.markdown(
            "Une valeur négative (rouge) signifie que quand la variable météo **augmente**, "
            "la régularité **diminue**. Par exemple, plus il y a de jours de gel, plus les trains "
            "sont irréguliers. Une valeur proche de 0 indique peu de lien linéaire."
        )


def _scatter_regression(df: pd.DataFrame):
    col1, col2 = st.columns([1, 3])

    with col1:
        available = [col for col in WEATHER_VARS if col in df.columns and df[col].notna().sum() > 10]
        selected_var = st.selectbox(
            "Variable météo",
            available,
            format_func=lambda c: WEATHER_VARS.get(c, c),
            key="weather_scatter_var",
        )

    with col2:
        plot_df = df[["region", "year_month", "feat_season", selected_var, "regularity_pct"]].dropna()
        if plot_df.empty:
            st.info("Pas assez de données pour ce graphique.")
            return

        # Regression line
        slope, intercept, r, p, _ = stats.linregress(plot_df[selected_var], plot_df["regularity_pct"])
        x_line = np.linspace(plot_df[selected_var].min(), plot_df[selected_var].max(), 100)
        y_line = slope * x_line + intercept

        fig = go.Figure()
        for season, color in SEASON_COLORS.items():
            sub = plot_df[plot_df["feat_season"] == season]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub[selected_var],
                y=sub["regularity_pct"],
                mode="markers",
                name=SEASON_FR.get(season, season),
                marker=dict(color=color, size=5, opacity=0.65),
                hovertemplate=(
                    f"<b>%{{customdata[0]}}</b> — %{{customdata[1]}}<br>"
                    f"{WEATHER_VARS[selected_var]}: %{{x:.1f}}<br>"
                    "Régularité: <b>%{y:.1f}%</b><extra></extra>"
                ),
                customdata=sub[["region", "year_month"]].values,
            ))

        fig.add_trace(go.Scatter(
            x=x_line, y=y_line,
            mode="lines",
            line=dict(color="black", width=2, dash="dash"),
            name=f"Tendance (r={r:.2f}, p={p:.3f})",
            hoverinfo="skip",
        ))
        fig.update_layout(
            template=PLOTLY_THEME,
            title=f"Régularité vs {WEATHER_VARS[selected_var]}",
            xaxis_title=WEATHER_VARS[selected_var],
            yaxis_title="Régularité (%)",
            legend=dict(orientation="h", y=-0.18),
            height=400,
            margin=dict(t=50, b=60),
        )
        st.plotly_chart(fig, width="stretch")


def _extreme_impact_boxplots(df: pd.DataFrame):
    flags_available = [f for f in EXTREME_FLAGS if f in df.columns]
    if not flags_available:
        return

    fig = go.Figure()
    palette = ["#CE1126", "#E74C3C", "#9B59B6", "#2980B9", "#F39C12"]

    for i, (flag, label) in enumerate(EXTREME_FLAGS.items()):
        if flag not in df.columns:
            continue
        without = df[df[flag] == 0]["regularity_pct"].dropna()
        with_ = df[df[flag] == 1]["regularity_pct"].dropna()

        color = palette[i % len(palette)]
        fig.add_trace(go.Box(
            y=without,
            name=f"Sans {label}",
            legendgroup=label,
            marker_color="#BDC3C7",
            offsetgroup=f"{i}_0",
            hovertemplate=f"Sans {label}<br>%{{y:.1f}}%<extra></extra>",
        ))
        fig.add_trace(go.Box(
            y=with_,
            name=f"Avec {label}",
            legendgroup=label,
            marker_color=color,
            offsetgroup=f"{i}_1",
            hovertemplate=f"Avec {label}<br>%{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        template=PLOTLY_THEME,
        title="Impact des événements extrêmes sur la régularité",
        boxmode="group",
        yaxis_title="Régularité (%)",
        xaxis_title=None,
        height=420,
        legend=dict(orientation="h", y=-0.2, font=dict(size=9)),
        margin=dict(t=50, b=80),
    )
    st.plotly_chart(fig, width="stretch")


def _dual_axis_temp(df: pd.DataFrame):
    monthly = (
        df.groupby("year_month_dt")
        .agg(mean_reg=("regularity_pct", "mean"), mean_temp=("temp_mean_c", "mean"))
        .reset_index()
        .sort_values("year_month_dt")
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=monthly["year_month_dt"], y=monthly["mean_reg"],
            mode="lines", name="Régularité",
            line=dict(color=SNCF_RED, width=2),
            hovertemplate="%{x|%b %Y}<br>Régularité: <b>%{y:.1f}%</b><extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["year_month_dt"], y=monthly["mean_temp"],
            mode="lines", name="Température (°C)",
            line=dict(color="#4A90D9", width=1.5, dash="dot"),
            hovertemplate="%{x|%b %Y}<br>Temp: <b>%{y:.1f}°C</b><extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Régularité (%)", secondary_y=False, range=[75, 100])
    fig.update_yaxes(title_text="Température (°C)", secondary_y=True)
    fig.update_layout(
        template=PLOTLY_THEME,
        title="Régularité et température (double axe)",
        xaxis_title=None,
        legend=dict(orientation="h", y=-0.15),
        height=360,
        margin=dict(t=50, b=50),
    )
    st.plotly_chart(fig, width="stretch")


def render(df: pd.DataFrame):
    st.markdown("### 🌦️ Impact de la météo")
    _correlation_bar(df)
    st.divider()
    st.markdown("#### Nuage de points météo × régularité")
    _scatter_regression(df)
    st.divider()
    _extreme_impact_boxplots(df)
    st.divider()
    _dual_axis_temp(df)
