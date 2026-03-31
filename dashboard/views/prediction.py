"""
Tab 5 — Prédiction : estimation de la régularité pour un mois futur.
"""

import calendar
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PLOTLY_THEME = "plotly_white"
SNCF_RED = "#CE1126"

MONTH_FR = {
    1: "Janvier", 2: "Février", 3: "Mars", 4: "Avril",
    5: "Mai", 6: "Juin", 7: "Juillet", 8: "Août",
    9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Décembre",
}

SEASON_BY_MONTH = {
    12: "❄️ Hiver", 1: "❄️ Hiver", 2: "❄️ Hiver",
    3: "🌸 Printemps", 4: "🌸 Printemps", 5: "🌸 Printemps",
    6: "☀️ Été", 7: "☀️ Été", 8: "☀️ Été",
    9: "🍂 Automne", 10: "🍂 Automne", 11: "🍂 Automne",
}


def _gauge(pred: float, pred_low: float, pred_high: float, risk_color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred,
        number={"suffix": "%", "font": {"size": 40}},
        delta={"reference": 90, "valueformat": ".1f", "suffix": "%"},
        gauge={
            "axis": {"range": [70, 100], "ticksuffix": "%"},
            "bar": {"color": risk_color, "thickness": 0.3},
            "steps": [
                {"range": [70, 85], "color": "#FADBD8"},
                {"range": [85, 90], "color": "#FDEBD0"},
                {"range": [90, 100], "color": "#D5F5E3"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.8,
                "value": 90,
            },
        },
        title={"text": "Régularité prédite", "font": {"size": 16}},
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=40, b=10, l=30, r=30),
        template=PLOTLY_THEME,
    )
    return fig


def _interval_bar(pred: float, pred_low: float, pred_high: float):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Borne basse (P10)", "Prédiction centrale", "Borne haute (P90)"],
        y=[pred_low, pred, pred_high],
        marker_color=["#AED6F1", SNCF_RED, "#A9DFBF"],
        text=[f"{v:.1f}%" for v in [pred_low, pred, pred_high]],
        textposition="outside",
        hovertemplate="%{x}: <b>%{y:.1f}%</b><extra></extra>",
    ))
    fig.add_hline(y=90, line_dash="dash", line_color="black",
                  annotation_text="Seuil 90%", annotation_position="top right")
    fig.update_layout(
        template=PLOTLY_THEME,
        title="Intervalle de confiance [P10 – P90]",
        yaxis=dict(range=[70, 100], ticksuffix="%"),
        height=300,
        margin=dict(t=50, b=20),
        showlegend=False,
    )
    return fig


def render(df_full):
    st.markdown("### 🔮 Prédiction de la régularité")
    st.markdown(
        "Estimez la régularité TER d'une région pour un mois donné. "
        "Le modèle utilise les normales climatologiques historiques et l'historique récent de la région."
    )

    # Check if model exists
    from pathlib import Path
    models_dir = Path(__file__).parents[2] / "models"
    if not (models_dir / "model_gbr.pkl").exists():
        st.error(
            "Modèle non entraîné. Exécutez d'abord le notebook `notebooks/02_modelisation.ipynb` "
            "pour générer les fichiers dans `/models/`."
        )
        return

    from src.model.predictor import TERPredictor

    @st.cache_resource
    def _load_predictor() -> TERPredictor:
        """Charge le modèle une seule fois et le garde en mémoire."""
        return TERPredictor()

    predictor = _load_predictor()

    # ── Controls ─────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 1, 1])

    regions_available = sorted(df_full["region"].unique())
    with col1:
        region = st.selectbox("Région", regions_available, key="pred_region")

    today = date.today()
    with col2:
        year = st.number_input("Année", min_value=2013, max_value=today.year + 2,
                               value=today.year, step=1, key="pred_year")
    with col3:
        month = st.selectbox("Mois", list(MONTH_FR.keys()),
                             format_func=lambda m: MONTH_FR[m],
                             index=today.month - 1, key="pred_month")

    year_month = f"{int(year):04d}-{int(month):02d}"

    if st.button("Calculer la prédiction", type="primary", use_container_width=True):
        with st.spinner("Calcul en cours…"):
            try:
                result = predictor.predict(region, year_month)
            except Exception as e:
                st.error(f"Erreur : {e}")
                return

        st.divider()

        # ── KPI row ──────────────────────────────────────────────────────────
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Prédiction centrale", f"{result['pred']:.1f}%")
        k2.metric("Borne basse (P10)",   f"{result['pred_low']:.1f}%")
        k3.metric("Borne haute (P90)",   f"{result['pred_high']:.1f}%")
        k4.metric("MAE modèle (CV)",     f"± {result['mae']:.2f}%")

        # Risk badge
        st.markdown(
            f"<div style='background:{result['risk_color']};color:white;padding:10px 20px;"
            f"border-radius:8px;display:inline-block;font-size:1.1em;font-weight:bold'>"
            f"Niveau de risque : {result['risk_level']}</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Saison : {SEASON_BY_MONTH[month]}  ·  "
            f"Période prédite : {MONTH_FR[month]} {int(year)}"
        )

        st.divider()

        # ── Charts ───────────────────────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(_gauge(result["pred"], result["pred_low"],
                                   result["pred_high"], result["risk_color"]),
                            use_container_width=True)
        with c2:
            st.plotly_chart(_interval_bar(result["pred"], result["pred_low"],
                                          result["pred_high"]),
                            use_container_width=True)

        st.divider()

        # ── Context ──────────────────────────────────────────────────────────
        st.markdown("#### Contexte utilisé pour la prédiction")
        c3, c4 = st.columns(2)

        with c3:
            st.markdown("**Normales climatologiques (historique région × mois)**")
            clim_df = (
                pd.DataFrame.from_dict(result["climatology"], orient="index", columns=["Valeur"])
                .reset_index().rename(columns={"index": "Variable"})
            )
            st.dataframe(clim_df, hide_index=True, use_container_width=True)

        with c4:
            st.markdown("**Historique récent de la région**")
            lags = result["lags_used"]
            lag_df = pd.DataFrame([
                {"Période": "Mois M-1", "Régularité": f"{lags['lag_1']:.1f}%" if lags['lag_1'] else "N/A"},
                {"Période": "Mois M-2", "Régularité": f"{lags['lag_2']:.1f}%" if lags['lag_2'] else "N/A"},
                {"Période": "Moy. 3 mois", "Régularité": f"{lags['rolling_mean_3']:.1f}%" if lags['rolling_mean_3'] else "N/A"},
            ])
            st.dataframe(lag_df, hide_index=True, use_container_width=True)

        # ── Disclaimer ───────────────────────────────────────────────────────
        st.info(
            "**Note méthodologique** : Les conditions météo utilisées sont des **normales climatologiques** "
            "(moyennes historiques par région et mois), pas des prévisions météo réelles. "
            "La prédiction ne tient pas compte des événements exceptionnels (grèves, incidents). "
            f"Précision du modèle (CV walk-forward) : MAE = {result['mae']:.2f} points."
        )
    else:
        st.markdown(
            f"*Sélectionnez une région et un mois, puis cliquez sur **Calculer la prédiction**.*"
        )
