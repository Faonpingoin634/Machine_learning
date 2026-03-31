"""
data_loader.py — Cached data loading and preprocessing.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).parents[1] / "data" / "processed" / "enriched_ter.csv"

# Key disruption events to annotate on charts
DISRUPTION_EVENTS = [
    {"date": "2018-04", "label": "Grève avril 2018", "color": "#E74C3C"},
    {"date": "2019-12", "label": "Grève déc. 2019", "color": "#E74C3C"},
    {"date": "2020-03", "label": "COVID-19", "color": "#8E44AD"},
    {"date": "2022-01", "label": "Tempête Eunice", "color": "#2980B9"},
    {"date": "2023-03", "label": "Grève mars 2023", "color": "#E74C3C"},
]


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    df["year_month_dt"] = pd.to_datetime(df["year_month"], format="%Y-%m")
    df["cancellation_rate"] = (
        df["trains_cancelled"] / df["trains_planned"].replace(0, np.nan)
    ).fillna(0)
    df["late_rate"] = (
        df["trains_late"] / df["trains_operated"].replace(0, np.nan)
    ).fillna(0)
    df["region"] = df["region"].str.strip()
    return df


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    mask = (
        (df["year_month"] >= filters["date_range"][0])
        & (df["year_month"] <= filters["date_range"][1])
    )
    if filters["regions"]:
        mask &= df["region"].isin(filters["regions"])
    if filters["seasons"]:
        mask &= df["feat_season"].isin(filters["seasons"])
    if filters["extreme_only"]:
        mask &= df["feat_any_extreme"] == 1
    return df[mask].copy()
