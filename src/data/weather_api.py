"""
weather_api.py
--------------
Fetch monthly historical weather for French regions via Open-Meteo Archive API.
No API key required. Data is aggregated from daily to monthly statistics.

Strategy: one API call per (region, year), then resample to monthly.
This reduces ~4,800 calls (per-month) to ~434 calls (31 regions × 14 years),
while staying well within Open-Meteo free-tier rate limits.

Open-Meteo archive docs: https://open-meteo.com/en/docs/historical-weather-api
"""

import time
import logging
from typing import Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Open-Meteo configuration
# ---------------------------------------------------------------------------

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

DAILY_VARIABLES = [
    "temperature_2m_mean",   # °C – daily mean 2-m air temperature
    "temperature_2m_min",    # °C – daily minimum (used to count frost days)
    "temperature_2m_max",    # °C – daily maximum (used to detect heatwaves)
    "precipitation_sum",     # mm – daily total precipitation
    "snowfall_sum",          # cm – daily snowfall
    "wind_speed_10m_max",    # km/h – daily maximum wind gust
]

# Thresholds for extreme-event flags (meteorology conventions + domain knowledge)
FROST_THRESHOLD_C = 0.0       # day is a frost day when Tmin < 0 °C
HEATWAVE_THRESHOLD_C = 35.0   # day is a heatwave day when Tmax > 35 °C
STORM_WIND_KMH = 80.0         # day is a storm day when wind_max > 80 km/h
HEAVY_RAIN_MM = 20.0          # day is heavy-rain day when precip > 20 mm
SNOW_CM = 1.0                 # day has significant snow when snowfall > 1 cm

# Retry / rate-limit settings
MAX_RETRIES = 4
BASE_RETRY_DELAY_S = 10   # exponential backoff starting point


# ---------------------------------------------------------------------------
# Low-level: fetch one year of daily data for one location
# ---------------------------------------------------------------------------

def _fetch_year_daily(
    lat: float,
    lon: float,
    year: int,
    timezone: str = "Europe/Paris",
) -> Optional[pd.DataFrame]:
    """Fetch daily weather for a calendar year at a given location.

    Returns a DataFrame with a DatetimeIndex, one column per variable,
    or None on unrecoverable error.
    """
    start_date = f"{year}-01-01"
    # Archive data lags by ~5 days; cap end_date to avoid 400 errors on future dates
    latest_available = (pd.Timestamp.utcnow() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    end_date = min(f"{year}-12-31", latest_available)

    params = {
        "latitude":   lat,
        "longitude":  lon,
        "start_date": start_date,
        "end_date":   end_date,
        "daily":      ",".join(DAILY_VARIABLES),
        "timezone":   timezone,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=30)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            delay = BASE_RETRY_DELAY_S * (2 ** (attempt - 1))
            logger.warning(
                "Attempt %d/%d failed for (lat=%.2f, lon=%.2f, year=%d): %s — retrying in %ds",
                attempt, MAX_RETRIES, lat, lon, year, exc, delay,
            )
            if attempt == MAX_RETRIES:
                logger.error("Giving up on (lat=%.2f, lon=%.2f, year=%d).", lat, lon, year)
                return None
            time.sleep(delay)

    payload = resp.json()
    if "daily" not in payload:
        logger.error("Unexpected API response for year %d: %s", year, payload)
        return None

    daily = pd.DataFrame(payload["daily"])
    daily["time"] = pd.to_datetime(daily["time"])
    daily = daily.set_index("time")
    return daily


# ---------------------------------------------------------------------------
# Aggregate daily → monthly
# ---------------------------------------------------------------------------

def _daily_to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Resample a daily weather DataFrame into monthly summary statistics."""
    daily = daily.copy()
    daily["is_frost"]      = (daily["temperature_2m_min"] < FROST_THRESHOLD_C).astype(int)
    daily["is_heatwave"]   = (daily["temperature_2m_max"] > HEATWAVE_THRESHOLD_C).astype(int)
    daily["is_storm"]      = (daily["wind_speed_10m_max"] > STORM_WIND_KMH).astype(int)
    daily["is_heavy_rain"] = (daily["precipitation_sum"]  > HEAVY_RAIN_MM).astype(int)
    daily["is_snow"]       = (daily["snowfall_sum"]        > SNOW_CM).astype(int)

    monthly = daily.resample("MS").agg(
        temp_mean_c          = ("temperature_2m_mean", "mean"),
        temp_min_c           = ("temperature_2m_min",  "min"),
        temp_max_c           = ("temperature_2m_max",  "max"),
        precip_total_mm      = ("precipitation_sum",   "sum"),
        precip_mean_daily_mm = ("precipitation_sum",   "mean"),
        snowfall_total_cm    = ("snowfall_sum",         "sum"),
        wind_max_kmh         = ("wind_speed_10m_max",   "max"),
        wind_mean_kmh        = ("wind_speed_10m_max",   "mean"),
        frost_days           = ("is_frost",             "sum"),
        heatwave_days        = ("is_heatwave",          "sum"),
        storm_days           = ("is_storm",             "sum"),
        heavy_rain_days      = ("is_heavy_rain",        "sum"),
        snow_days            = ("is_snow",              "sum"),
        n_days               = ("temperature_2m_mean",  "count"),
    )

    monthly["frost_ratio"] = monthly["frost_days"] / monthly["n_days"]
    monthly["storm_ratio"] = monthly["storm_days"] / monthly["n_days"]

    monthly.index = monthly.index.strftime("%Y-%m")
    monthly.index.name = "year_month"
    return monthly.reset_index()


# ---------------------------------------------------------------------------
# Public API: fetch all months for one region, year by year
# ---------------------------------------------------------------------------

def fetch_region_weather(
    region: str,
    lat: float,
    lon: float,
    years: list[int],
    request_delay_s: float = 1.5,
) -> Optional[pd.DataFrame]:
    """Fetch complete monthly weather history for one region.

    Makes one API call per calendar year, then concatenates.

    Parameters
    ----------
    region : str
    lat, lon : float
    years : list[int]  calendar years to fetch
    request_delay_s : float  delay between consecutive year calls

    Returns
    -------
    pd.DataFrame  columns: [year_month, region, lat, lon, <weather cols>]
    """
    frames = []
    for i, year in enumerate(years):
        daily = _fetch_year_daily(lat, lon, year)
        if daily is not None:
            monthly = _daily_to_monthly(daily)
            frames.append(monthly)
        if i < len(years) - 1:
            time.sleep(request_delay_s)

    if not frames:
        return None

    result = pd.concat(frames, ignore_index=True)
    result["region"] = region
    result["lat"]    = lat
    result["lon"]    = lon
    return result


# ---------------------------------------------------------------------------
# Batch fetcher for all regions
# ---------------------------------------------------------------------------

def fetch_weather_for_grid(
    region_coords: dict[str, tuple[float, float]],
    year_months: list[str],
    request_delay_s: float = 1.5,
) -> pd.DataFrame:
    """Fetch weather for every region × month in year_months.

    Makes one API call per (region, year). Total calls ≈ len(regions) × n_years.

    Parameters
    ----------
    region_coords : dict  region → (lat, lon)
    year_months   : list[str]  sorted 'YYYY-MM' strings
    request_delay_s : float  delay between year-calls within a region

    Returns
    -------
    pd.DataFrame  one row per (region, year_month) with all weather features.
    """
    ym_set  = set(year_months)
    years   = sorted({int(ym[:4]) for ym in year_months})

    frames = []
    total_regions = len(region_coords)

    for i, (region, (lat, lon)) in enumerate(region_coords.items(), 1):
        logger.info("Fetching %s (%d/%d) …", region, i, total_regions)
        df = fetch_region_weather(region, lat, lon, years, request_delay_s)
        if df is not None:
            df = df[df["year_month"].isin(ym_set)]
            frames.append(df)
        # Pause between regions (avoid burst after many year-calls)
        if i < total_regions:
            time.sleep(request_delay_s)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["region", "year_month"]).reset_index(drop=True)
    return result
