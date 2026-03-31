"""
app.py — Point d'entrée du dashboard SNCF TER.

Lancement :
    streamlit run app.py
ou :
    python app.py
"""

import streamlit as st

st.set_page_config(
    page_title="SNCF TER — Régularité & Météo",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS custom minimal ──────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Header bar */
  [data-testid="stHeader"] { background: #CE1126; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #F7F7F7; border-right: 1px solid #E0E0E0; }
  [data-testid="stSidebar"] .stMarkdown h1,
  [data-testid="stSidebar"] .stMarkdown h2,
  [data-testid="stSidebar"] .stMarkdown h3 { color: #CE1126; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #FFFFFF;
    border: 1px solid #E8E8E8;
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }

  /* Tab active indicator */
  .stTabs [data-baseweb="tab-list"] { gap: 6px; }
  .stTabs [data-baseweb="tab"] { padding: 8px 16px; border-radius: 6px 6px 0 0; }

  /* Divider */
  hr { border-color: #EEEEEE; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ────────────────────────────────────────────────────────────
from dashboard.data_loader import load_data, apply_filters

df_full = load_data()
all_regions = sorted(df_full["region"].unique())
all_months  = sorted(df_full["year_month"].unique())

# ── Sidebar filters ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚆 SNCF TER")
    st.markdown("**Prototype d'aide à la décision**  \n*Données 2013 – 2026*")
    st.divider()

    st.markdown("### Filtres")

    date_min, date_max = all_months[0], all_months[-1]
    date_range = st.select_slider(
        "Période",
        options=all_months,
        value=(date_min, date_max),
        key="date_range",
    )

    regions = st.multiselect(
        "Régions",
        all_regions,
        default=all_regions,
        key="regions",
    )

    seasons = st.multiselect(
        "Saisons",
        ["winter", "spring", "summer", "autumn"],
        default=["winter", "spring", "summer", "autumn"],
        format_func=lambda s: {"winter":"Hiver","spring":"Printemps","summer":"Été","autumn":"Automne"}[s],
        key="seasons",
    )

    extreme_only = st.checkbox("Événements extrêmes uniquement", value=False, key="extreme_only")

    if st.button("↺ Réinitialiser les filtres", use_container_width=True):
        for key in ["date_range", "regions", "seasons", "extreme_only"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    st.divider()
    n_filtered = len(apply_filters(df_full, {
        "date_range": date_range,
        "regions": regions,
        "seasons": seasons,
        "extreme_only": extreme_only,
    }))
    st.caption(f"**{n_filtered:,}** lignes sélectionnées / {len(df_full):,} total".replace(",", "\u202f"))

# ── Apply filters ───────────────────────────────────────────────────────────
filters = {
    "date_range": date_range,
    "regions": regions,
    "seasons": seasons,
    "extreme_only": extreme_only,
}
df = apply_filters(df_full, filters)

# Previous period for delta KPIs (same duration, shifted back 1 year)
try:
    prev_start = str(int(date_range[0][:4]) - 1) + date_range[0][4:]
    prev_end   = str(int(date_range[1][:4]) - 1) + date_range[1][4:]
    df_prev = apply_filters(df_full, {**filters, "date_range": (prev_start, prev_end)})
    df_prev = df_prev if not df_prev.empty else None
except Exception:
    df_prev = None

# ── Main header ─────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='color:#CE1126;margin-bottom:4px'>🚆 SNCF TER — Régularité & Météo</h1>"
    "<p style='color:#6C757D;margin-top:0'>Prototype d'aide à la décision · 2026</p>",
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("Aucune donnée ne correspond aux filtres sélectionnés. Ajustez les filtres dans le panneau latéral.")
    st.stop()

# ── Tabs ─────────────────────────────────────────────────────────────────────
from dashboard.views import overview, regional, weather, explorer, prediction

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Vue d'ensemble",
    "🗺️ Analyse régionale",
    "🌦️ Impact météo",
    "🔍 Explorateur",
    "🔮 Prédiction",
])

with tab1:
    overview.render(df, df_prev)

with tab2:
    regional.render(df)

with tab3:
    weather.render(df)

with tab4:
    explorer.render(df)

with tab5:
    prediction.render(df_full)


# ── python app.py shortcut ───────────────────────────────────────────────────
if __name__ == "__main__":
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
