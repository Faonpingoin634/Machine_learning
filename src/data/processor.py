"""
processor.py
------------
Map SNCF TER regions to geographic coordinates, fetch historical weather,
engineer features, and produce the enriched dataset.

Usage (from project root):
    python -m src.data.processor

Output: data/processed/enriched_ter.csv
"""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.weather_api import fetch_weather_for_grid

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "regularite-mensuelle-ter.csv"
WEATHER_CACHE = ROOT / "data" / "processed" / "weather_cache.csv"
OUTPUT_CSV = ROOT / "data" / "processed" / "enriched_ter.csv"

# ---------------------------------------------------------------------------
# Region → representative city coordinates
# Covers both pre-2016 (old) and post-2016 (new) French administrative regions.
# Coordinates are for the regional capital / main railway hub.
# ---------------------------------------------------------------------------

REGION_COORDS: dict[str, tuple[float, float]] = {
    # ── Old regions (pre-2016 reform) ──────────────────────────────────────
    "Alsace":                      (48.58,  7.75),   # Strasbourg
    "Aquitaine":                   (44.84, -0.58),   # Bordeaux
    "Auvergne":                    (45.78,  3.09),   # Clermont-Ferrand
    "Basse Normandie":             (49.18, -0.37),   # Caen
    "Bourgogne":                   (47.32,  5.04),   # Dijon
    "Bretagne":                    (48.11, -1.68),   # Rennes
    "Centre":                      (47.90,  1.90),   # Orléans
    "Champagne Ardenne":           (49.26,  4.03),   # Reims
    "Franche Comté":               (47.24,  6.02),   # Besançon
    "Haute Normandie":             (49.44,  1.10),   # Rouen
    "Languedoc Roussillon":        (43.61,  3.88),   # Montpellier
    "Limousin":                    (45.85,  1.26),   # Limoges
    "Lorraine":                    (49.12,  6.18),   # Metz
    "Midi Pyrénées":               (43.60,  1.44),   # Toulouse
    "Nord Pas de Calais":          (50.63,  3.06),   # Lille
    "Pays-de-la-Loire":            (47.22, -1.55),   # Nantes
    "Picardie":                    (49.89,  2.30),   # Amiens
    "Poitou Charentes":            (46.58,  0.34),   # Poitiers
    "Provence Alpes Côte d'Azur": (43.30,  5.37),   # Marseille
    "Rhône Alpes":                 (45.75,  4.85),   # Lyon
    # ── New regions (post-2016 reform) ─────────────────────────────────────
    "Auvergne-Rhône-Alpes":       (45.75,  4.85),   # Lyon
    "Bourgogne-Franche-Comté":    (47.32,  5.04),   # Dijon
    "Centre Val-de-Loire":         (47.90,  1.90),   # Orléans
    "Grand Est":                   (48.58,  7.75),   # Strasbourg
    "Hauts-de-France":             (50.63,  3.06),   # Lille
    "Normandie":                   (49.44,  1.10),   # Rouen
    "Nouvelle Aquitaine":          (44.84, -0.58),   # Bordeaux
    "Occitanie":                   (43.60,  1.44),   # Toulouse
    # ── SNCF operational entities ──────────────────────────────────────────
    "Loire Océan":                 (47.22, -1.55),   # Nantes (Pays de la Loire hub)
    "Sud Azur":                    (43.70,  7.27),   # Nice (eastern PACA)
    "Etoile Amiens":               (49.89,  2.30),   # Amiens
}

# ---------------------------------------------------------------------------
# Seasonality helpers
# ---------------------------------------------------------------------------

def _season(month: int) -> str:
    """Map calendar month to meteorological season (Northern Hemisphere)."""
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


# ---------------------------------------------------------------------------
# Step 1: Load and clean the TER regularity dataset
# ---------------------------------------------------------------------------

def load_ter(path: Path) -> pd.DataFrame:
    """Load the raw TER CSV into a clean DataFrame.

    The file uses UTF-8 BOM encoding and semicolon separators.
    """
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    # Normalise column names to snake_case ASCII for downstream ease
    col_map = {
        df.columns[0]: "year_month",
        df.columns[1]: "region",
        df.columns[2]: "trains_planned",
        df.columns[3]: "trains_operated",
        df.columns[4]: "trains_cancelled",
        df.columns[5]: "trains_late",
        df.columns[6]: "regularity_pct",
        df.columns[7]: "trains_on_time_per_late",
        df.columns[8]: "comment",
    }
    df = df.rename(columns=col_map)

    # Drop rows with no date or regularity (malformed comment rows)
    df = df.dropna(subset=["year_month", "regularity_pct"])
    df = df[df["year_month"].str.match(r"^\d{4}-\d{2}$", na=False)].copy()

    df["year_month"] = df["year_month"].astype(str)
    df["region"] = df["region"].str.strip()

    logger.info("TER dataset loaded: %d rows, %d regions, %s → %s",
                len(df), df["region"].nunique(),
                df["year_month"].min(), df["year_month"].max())
    return df


# ---------------------------------------------------------------------------
# Step 2: Fetch (or load cached) weather data
# ---------------------------------------------------------------------------

def get_weather_data(ter_df: pd.DataFrame) -> pd.DataFrame:
    """Return monthly weather for every (region, year_month) in ter_df.

    Weather is cached at WEATHER_CACHE to avoid re-fetching (~3 000 API calls).
    Delete the cache file to force a full refresh.
    """
    # Determine which regions actually appear in the data
    known_regions = {r for r in ter_df["region"].unique() if r in REGION_COORDS}
    unknown_regions = set(ter_df["region"].unique()) - known_regions
    if unknown_regions:
        logger.warning("No coordinates for regions (will be dropped): %s", unknown_regions)

    year_months = sorted(ter_df["year_month"].unique())

    # Load cache if it exists
    if WEATHER_CACHE.exists():
        cached = pd.read_csv(WEATHER_CACHE, dtype={"year_month": str})
        cached_keys = set(zip(cached["region"], cached["year_month"]))
        needed_keys = {
            (r, ym) for r in known_regions for ym in year_months
        }
        missing_keys = needed_keys - cached_keys
    else:
        cached = pd.DataFrame()
        missing_keys = {
            (r, ym) for r in known_regions for ym in year_months
        }

    if missing_keys:
        # Build a sub-grid for missing (region, year_month) pairs
        missing_regions = {r for r, _ in missing_keys}
        missing_ym = sorted({ym for _, ym in missing_keys})
        sub_coords = {r: REGION_COORDS[r] for r in missing_regions}

        logger.info(
            "Fetching %d missing (region × month) combinations from Open-Meteo …",
            len(missing_keys),
        )
        new_df = fetch_weather_for_grid(sub_coords, missing_ym)

        # Filter to exactly the missing keys (grid may over-fetch)
        if not new_df.empty:
            new_df = new_df[
                new_df.apply(lambda row: (row["region"], row["year_month"]) in missing_keys, axis=1)
            ]

        weather = pd.concat([cached, new_df], ignore_index=True) if not cached.empty else new_df

        # Persist cache
        WEATHER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        weather.to_csv(WEATHER_CACHE, index=False)
        logger.info("Weather cache saved → %s", WEATHER_CACHE)
    else:
        weather = cached
        logger.info("All weather data served from cache (%d rows).", len(weather))

    return weather


# ---------------------------------------------------------------------------
# Step 3: Engineer features
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add seasonality and extreme-event features to the merged dataset.

    All derived columns are prefixed 'feat_' for traceability.
    """
    # ── Temporal features (seasonality) ─────────────────────────────────────
    ts = pd.to_datetime(df["year_month"], format="%Y-%m")
    df["feat_year"] = ts.dt.year
    df["feat_month"] = ts.dt.month
    df["feat_season"] = ts.dt.month.map(_season)
    # Cyclical encoding of month (avoids discontinuity at Dec/Jan boundary)
    df["feat_month_sin"] = np.sin(2 * np.pi * df["feat_month"] / 12)
    df["feat_month_cos"] = np.cos(2 * np.pi * df["feat_month"] / 12)

    # ── Binary extreme-event flags ───────────────────────────────────────────
    # Any frost in the month → likely ice/snow disruptions
    df["feat_has_frost"] = (df["frost_days"] > 0).astype(int)
    # Severe frost: more than 10 frost days in the month
    df["feat_severe_frost"] = (df["frost_days"] >= 10).astype(int)
    # Any storm day
    df["feat_has_storm"] = (df["storm_days"] > 0).astype(int)
    # Significant snowfall month
    df["feat_has_snow"] = (df["snow_days"] > 0).astype(int)
    # Heatwave month (≥ 3 consecutive is official, here we flag any day > 35°C)
    df["feat_has_heatwave"] = (df["heatwave_days"] > 0).astype(int)
    df["feat_severe_heatwave"] = (df["heatwave_days"] >= 3).astype(int)
    # Heavy rain
    df["feat_has_heavy_rain"] = (df["heavy_rain_days"] > 0).astype(int)
    # Any extreme event (union of the above)
    df["feat_any_extreme"] = (
        df[["feat_has_frost", "feat_has_storm", "feat_has_snow",
            "feat_has_heatwave", "feat_has_heavy_rain"]].max(axis=1)
    )

    # ── Continuous weather features ──────────────────────────────────────────
    df["feat_temp_mean_c"] = df["temp_mean_c"]
    df["feat_temp_amplitude_c"] = df["temp_max_c"] - df["temp_min_c"]
    df["feat_precip_total_mm"] = df["precip_total_mm"]
    df["feat_snowfall_total_cm"] = df["snowfall_total_cm"]
    df["feat_wind_max_kmh"] = df["wind_max_kmh"]
    df["feat_frost_ratio"] = df["frost_ratio"]      # fraction of days with frost
    df["feat_storm_ratio"] = df["storm_ratio"]      # fraction of days with storm

    logger.info("Feature engineering complete. Total columns: %d", df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Step 4: Merge and save
# ---------------------------------------------------------------------------

def build_enriched_dataset() -> pd.DataFrame:
    """Full pipeline: load → fetch weather → engineer features → save."""
    # 1. Load TER
    ter = load_ter(RAW_CSV)

    # 2. Weather (cached)
    weather = get_weather_data(ter)

    # 3. Merge on (region, year_month)
    merged = ter.merge(weather, on=["region", "year_month"], how="left")
    n_missing = merged["temp_mean_c"].isna().sum()
    if n_missing:
        logger.warning(
            "%d rows have no weather data (unknown region or API failure).", n_missing
        )

    # 4. Feature engineering
    enriched = engineer_features(merged)

    # 5. Save
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    logger.info("Enriched dataset saved → %s  (%d rows × %d cols)",
                OUTPUT_CSV, enriched.shape[0], enriched.shape[1])
    return enriched


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = build_enriched_dataset()
    print(df[["year_month", "region", "regularity_pct",
              "feat_season", "feat_has_frost", "feat_has_storm",
              "feat_temp_mean_c", "feat_precip_total_mm"]].head(10).to_string())
