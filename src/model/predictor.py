"""
predictor.py
------------
Chargement du modèle entraîné et prédiction de la régularité TER.

Utilise les normales climatologiques (moyennes historiques par région × mois)
pour estimer les conditions météo d'un mois futur.

Classe principale : TERPredictor
  - Charge les artefacts une seule fois lors de l'instanciation
  - Expose la méthode predict(region, year_month)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "enriched_ter.csv"

FEATURES = [
    "region_enc",
    "feat_month_sin", "feat_month_cos", "feat_year",
    "feat_temp_mean_c", "feat_temp_amplitude_c",
    "feat_precip_total_mm", "feat_snowfall_total_cm",
    "feat_wind_max_kmh", "feat_frost_ratio", "feat_storm_ratio",
    "feat_has_frost", "feat_severe_frost", "feat_has_storm",
    "feat_has_snow", "feat_has_heatwave", "feat_has_heavy_rain",
    "lag_1", "lag_2", "rolling_mean_3",
]


class TERPredictor:
    """Prédictor de régularité TER.

    Charge les artefacts ML une seule fois en mémoire à l'instanciation,
    puis expose predict() pour toute requête ultérieure.
    """

    def __init__(self) -> None:
        self._model = joblib.load(MODELS_DIR / "model_gbr.pkl")
        self._model_low = joblib.load(MODELS_DIR / "model_gbr_low.pkl")
        self._model_high = joblib.load(MODELS_DIR / "model_gbr_high.pkl")
        self._le = joblib.load(MODELS_DIR / "label_encoder.pkl")
        with open(MODELS_DIR / "model_meta.json", encoding="utf-8") as f:
            self._meta = json.load(f)

        self._df = pd.read_csv(DATA_PATH, encoding="utf-8")
        self._climatology = self._build_climatology(self._df)

    # ------------------------------------------------------------------
    # Méthodes privées (helpers internes)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_climatology(df: pd.DataFrame) -> pd.DataFrame:
        """Calcule les normales météo moyennes par (région, mois)."""
        weather_cols = [
            "feat_temp_mean_c", "feat_temp_amplitude_c",
            "feat_precip_total_mm", "feat_snowfall_total_cm",
            "feat_wind_max_kmh", "feat_frost_ratio", "feat_storm_ratio",
            "feat_has_frost", "feat_severe_frost", "feat_has_storm",
            "feat_has_snow", "feat_has_heatwave", "feat_has_heavy_rain",
        ]
        df = df.copy()
        df["_month"] = pd.to_datetime(df["year_month"], format="%Y-%m").dt.month
        return (
            df.groupby(["region", "_month"])[weather_cols]
            .mean()
            .reset_index()
            .rename(columns={"_month": "month"})
        )

    def _build_lags(self, region: str, year_month: str) -> tuple[float, float, float]:
        """Retourne (lag_1, lag_2, rolling_mean_3) pour une région avant year_month."""
        region_df = (
            self._df[self._df["region"] == region]
            .sort_values("year_month")[["year_month", "regularity_pct"]]
            .dropna()
        )
        region_df = region_df[region_df["year_month"] < year_month]
        vals = region_df["regularity_pct"].values
        lag_1 = vals[-1] if len(vals) >= 1 else np.nan
        lag_2 = vals[-2] if len(vals) >= 2 else np.nan
        lag_3 = vals[-3] if len(vals) >= 3 else np.nan
        rolling = float(np.nanmean([lag_1, lag_2, lag_3]))
        return lag_1, lag_2, rolling

    @staticmethod
    def _risk_level(pred: float) -> tuple[str, str]:
        """Retourne (label, couleur_hex) selon le niveau de risque."""
        if pred >= 90:
            return "Faible", "#27AE60"
        if pred >= 85:
            return "Modéré", "#F39C12"
        return "Élevé", "#CE1126"

    # ------------------------------------------------------------------
    # Interface publique
    # ------------------------------------------------------------------

    def predict(self, region: str, year_month: str) -> dict:
        """Prédit la régularité TER pour une région et un mois donnés.

        Parameters
        ----------
        region : str
            Nom de la région (orthographe identique au dataset SNCF).
        year_month : str
            Mois cible au format "YYYY-MM".

        Returns
        -------
        dict avec les clés :
            pred        — prédiction centrale (%)
            pred_low    — borne pessimiste P10 (%)
            pred_high   — borne optimiste P90 (%)
            risk_level  — "Faible" / "Modéré" / "Élevé"
            risk_color  — couleur hexadécimale pour l'interface
            mae         — MAE du modèle en validation croisée (%)
            climatology — dict des normales météo utilisées
            lags_used   — dict des lags de régularité utilisés
        """
        if region not in self._le.classes_:
            raise ValueError(
                f"Région inconnue : {region!r}. "
                f"Régions disponibles : {list(self._le.classes_)}"
            )

        region_enc = int(self._le.transform([region])[0])
        month = int(year_month.split("-")[1])
        year = int(year_month.split("-")[0])
        month_sin = float(np.sin(2 * np.pi * month / 12))
        month_cos = float(np.cos(2 * np.pi * month / 12))

        clim_row = self._climatology[
            (self._climatology["region"] == region) & (self._climatology["month"] == month)
        ]
        if clim_row.empty:
            raise ValueError(
                f"Pas de données climatologiques pour {region!r} / mois {month}"
            )
        clim_vals = clim_row.iloc[0].to_dict()

        lag_1, lag_2, rolling_mean_3 = self._build_lags(region, year_month)

        feature_row = {
            "region_enc":             region_enc,
            "feat_month_sin":         month_sin,
            "feat_month_cos":         month_cos,
            "feat_year":              year,
            "feat_temp_mean_c":       clim_vals["feat_temp_mean_c"],
            "feat_temp_amplitude_c":  clim_vals["feat_temp_amplitude_c"],
            "feat_precip_total_mm":   clim_vals["feat_precip_total_mm"],
            "feat_snowfall_total_cm": clim_vals["feat_snowfall_total_cm"],
            "feat_wind_max_kmh":      clim_vals["feat_wind_max_kmh"],
            "feat_frost_ratio":       clim_vals["feat_frost_ratio"],
            "feat_storm_ratio":       clim_vals["feat_storm_ratio"],
            "feat_has_frost":         clim_vals["feat_has_frost"],
            "feat_severe_frost":      clim_vals["feat_severe_frost"],
            "feat_has_storm":         clim_vals["feat_has_storm"],
            "feat_has_snow":          clim_vals["feat_has_snow"],
            "feat_has_heatwave":      clim_vals["feat_has_heatwave"],
            "feat_has_heavy_rain":    clim_vals["feat_has_heavy_rain"],
            "lag_1":                  lag_1,
            "lag_2":                  lag_2,
            "rolling_mean_3":         rolling_mean_3,
        }

        X = pd.DataFrame([feature_row])[FEATURES]

        pred = float(np.clip(self._model.predict(X)[0], 0, 100))
        pred_low = float(np.clip(self._model_low.predict(X)[0], 0, 100))
        pred_high = float(np.clip(self._model_high.predict(X)[0], 0, 100))

        risk_level, risk_color = self._risk_level(pred)

        climatology = {
            "Température moy. (°C)": round(clim_vals["feat_temp_mean_c"], 1),
            "Précipitations (mm)":   round(clim_vals["feat_precip_total_mm"], 1),
            "Neige (cm)":            round(clim_vals["feat_snowfall_total_cm"], 1),
            "Vent max (km/h)":       round(clim_vals["feat_wind_max_kmh"], 1),
            "Risque gel":            "Oui" if clim_vals["feat_has_frost"] > 0.5 else "Non",
            "Risque tempête":        "Oui" if clim_vals["feat_has_storm"] > 0.5 else "Non",
        }

        return {
            "pred":       round(pred, 1),
            "pred_low":   round(pred_low, 1),
            "pred_high":  round(pred_high, 1),
            "risk_level": risk_level,
            "risk_color": risk_color,
            "mae":        self._meta["cv_mae_mean"],
            "climatology": climatology,
            "lags_used": {
                "lag_1":         round(lag_1, 1) if not np.isnan(lag_1) else None,
                "lag_2":         round(lag_2, 1) if not np.isnan(lag_2) else None,
                "rolling_mean_3": round(rolling_mean_3, 1) if not np.isnan(rolling_mean_3) else None,
            },
        }


# ---------------------------------------------------------------------------
# Compatibilité ascendante : fonction module-level utilisée par les anciens
# appels directs (ex: from src.model.predictor import predict)
# ---------------------------------------------------------------------------

def predict(region: str, year_month: str) -> dict:
    """Raccourci fonctionnel — crée un TERPredictor et prédit.

    Préférer l'instanciation directe de TERPredictor pour les contextes
    où plusieurs prédictions sont effectuées (évite les rechargements disque).
    """
    return TERPredictor().predict(region, year_month)
