"""
Tab 4 — Explorateur de données : table filtrée + export.
"""

import pandas as pd
import streamlit as st

DISPLAY_COLS = [
    "year_month", "region", "feat_season",
    "regularity_pct", "trains_planned", "trains_cancelled",
    "trains_late", "cancellation_rate",
    "temp_mean_c", "frost_days", "snow_days",
    "heavy_rain_days", "wind_max_kmh",
    "feat_has_frost", "feat_has_storm", "feat_has_heatwave",
    "feat_any_extreme", "comment",
]


def render(df: pd.DataFrame):
    st.markdown("### 🔍 Explorateur de données")

    n = len(df)
    st.info(f"**{n:,}** lignes correspondant aux filtres sélectionnés.".replace(",", "\u202f"))

    # Column selector
    with st.expander("Colonnes à afficher", expanded=False):
        all_cols = [c for c in DISPLAY_COLS if c in df.columns]
        selected_cols = st.multiselect(
            "Sélectionner les colonnes",
            all_cols,
            default=all_cols,
            key="explorer_cols",
        )

    display_df = df[selected_cols].copy() if selected_cols else df[DISPLAY_COLS].copy()

    # Format percentages for display
    if "regularity_pct" in display_df.columns:
        display_df["regularity_pct"] = display_df["regularity_pct"].round(2)
    if "cancellation_rate" in display_df.columns:
        display_df["cancellation_rate"] = (display_df["cancellation_rate"] * 100).round(3)

    col_config = {}
    if "regularity_pct" in display_df.columns:
        col_config["regularity_pct"] = st.column_config.ProgressColumn(
            "Régularité (%)", min_value=70, max_value=100, format="%.1f%%"
        )
    if "cancellation_rate" in display_df.columns:
        col_config["cancellation_rate"] = st.column_config.NumberColumn(
            "Annulation (%)", format="%.3f%%"
        )
    if "comment" in display_df.columns:
        col_config["comment"] = st.column_config.TextColumn("Commentaire", width="large")
    if "feat_any_extreme" in display_df.columns:
        col_config["feat_any_extreme"] = st.column_config.CheckboxColumn("Événement extrême")
    if "feat_has_frost" in display_df.columns:
        col_config["feat_has_frost"] = st.column_config.CheckboxColumn("Gel")
    if "feat_has_storm" in display_df.columns:
        col_config["feat_has_storm"] = st.column_config.CheckboxColumn("Tempête")
    if "feat_has_heatwave" in display_df.columns:
        col_config["feat_has_heatwave"] = st.column_config.CheckboxColumn("Canicule")

    st.dataframe(
        display_df,
        width="stretch",
        height=450,
        column_config=col_config,
    )

    # Download
    csv_bytes = display_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ Télécharger la sélection (CSV)",
        data=csv_bytes,
        file_name="ter_regularity_filtered.csv",
        mime="text/csv",
    )

    # Descriptive stats
    with st.expander("Statistiques descriptives"):
        numeric_cols = display_df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            st.dataframe(
                display_df[numeric_cols].describe().round(2),
                width="stretch",
            )
