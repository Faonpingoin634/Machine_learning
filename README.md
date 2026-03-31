# Prédiction de la Régularité TER — SNCF Open Data

Projet Fil Rouge · Machine Learning appliqué au Développement Web

---

## Contexte

Les TER (Trains Express Régionaux) représentent un service public essentiel pour des millions de voyageurs. Ce projet construit un **système end-to-end** capable d'estimer la régularité mensuelle d'une région pour le mois suivant, en s'appuyant sur :

- les données historiques de régularité SNCF (2013-2026),
- les données météo historiques par région (Open-Meteo Archive API).

L'application est conçue comme un **prototype d'aide à la décision** : prédiction accompagnée d'un intervalle de confiance et d'un niveau de risque explicite.

---

## Résultats du modèle

| Métrique | Valeur |
|----------|--------|
| MAE (walk-forward CV) | **1.41 ± 0.19 %** |
| RMSE | 1.88 ± 0.24 % |
| R² | 0.652 ± 0.033 |
| Largeur intervalle [P10–P90] | ~3.9 points |

Le modèle améliore la baseline naïve (répéter le mois précédent) d'environ **15–20%** en MAE.

---

## Structure du projet

```
.
├── app.py                        # Dashboard Streamlit (point d'entrée)
├── notebooks/
│   ├── 01_exploration_donnees.ipynb   # EDA : structure, saisonnalité, anomalies
│   └── 02_modelisation.ipynb          # Pipeline ML : features, CV, modèles, exports
├── src/
│   ├── data/
│   │   ├── processor.py          # Pipeline ETL : chargement, météo, feature engineering
│   │   └── weather_api.py        # Client Open-Meteo : fetch, cache, agrégation mensuelle
│   └── model/
│       └── predictor.py          # Classe TERPredictor : inférence + intervalles de confiance
├── dashboard/
│   ├── data_loader.py            # Chargement et filtrage des données pour le dashboard
│   └── views/
│       ├── overview.py           # Onglet 1 : KPIs nationaux et tendance
│       ├── regional.py           # Onglet 2 : Analyse régionale
│       ├── weather.py            # Onglet 3 : Impact météo
│       ├── explorer.py           # Onglet 4 : Explorateur de données
│       └── prediction.py         # Onglet 5 : Interface de prédiction
├── data/
│   ├── raw/
│   │   └── regularite-mensuelle-ter.csv   # Source SNCF Open Data
│   └── processed/
│       ├── enriched_ter.csv               # Dataset enrichi (TER + météo + features)
│       └── weather_cache.csv              # Cache des appels Open-Meteo
├── models/
│   ├── model_gbr.pkl             # Gradient Boosting Regressor (prédiction centrale)
│   ├── model_gbr_low.pkl         # Modèle quantile P10 (borne pessimiste)
│   ├── model_gbr_high.pkl        # Modèle quantile P90 (borne optimiste)
│   ├── label_encoder.pkl         # Encodeur des noms de région
│   └── model_meta.json           # Métadonnées et métriques CV
└── .streamlit/
    └── config.toml               # Thème SNCF (rouge #CE1126)
```

---

## Installation

### Prérequis

Python 3.10+

```bash
pip install pandas numpy scikit-learn joblib requests streamlit plotly seaborn matplotlib scipy
```

### Lancer le dashboard

```bash
streamlit run app.py
```

Ouvre automatiquement [http://localhost:8501](http://localhost:8501).

---

## Pipeline de données (une seule fois)

Si le fichier `data/processed/enriched_ter.csv` n'existe pas :

```bash
python -m src.data.processor
```

Ce script :
1. Charge `data/raw/regularite-mensuelle-ter.csv`
2. Récupère les données météo historiques via Open-Meteo (~434 appels API, résultats mis en cache)
3. Génère 40+ features (temporelles, météo, événements extrêmes)
4. Sauvegarde `data/processed/enriched_ter.csv`

---

## Réentraîner le modèle (optionnel)

Les modèles entraînés sont déjà présents dans `models/`. Pour réentraîner :

```bash
jupyter notebook notebooks/02_modelisation.ipynb
```

Exécuter toutes les cellules — les artefacts dans `models/` seront écrasés.

---

## Architecture ML

### Problème

Régression supervisée : prédire `regularity_pct` (%) pour le mois M d'une région donnée.

### Features (20)

| Catégorie | Features |
|-----------|----------|
| Région | `region_enc` (LabelEncoder) |
| Temporel | `feat_month_sin`, `feat_month_cos`, `feat_year` |
| Météo continue | température, précipitations, neige, vent |
| Événements extrêmes | gel, tempête, neige, canicule, pluie forte |
| Lags | `lag_1`, `lag_2`, `rolling_mean_3` |

### Validation

**Walk-forward cross-validation** sur 5 folds chronologiques — aucune donnée future ne fuit dans l'entraînement.

### Incertitude

Deux modèles quantiles (GBR avec `loss="quantile"`) produisent les bornes P10 (pessimiste) et P90 (optimiste).

---

## Dashboard — 5 onglets

| Onglet | Contenu |
|--------|---------|
| **Vue nationale** | KPIs moyens, tendance nationale, heatmap régions × années |
| **Analyse régionale** | Série temporelle multi-régions, saisonnalité, annulations |
| **Impact météo** | Corrélations, scatter météo vs régularité, boxplots événements extrêmes |
| **Explorateur** | Table filtrée, sélection de colonnes, export CSV |
| **Prédiction** | Sélection région + mois → prédiction + intervalle + niveau de risque |

---

## Dataset source

**Régularité mensuelle TER** — SNCF Open Data  
[https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-ter/](https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-ter/)

Un train est considéré en retard à partir de **5 minutes** au terminus.

---

## Limites et note méthodologique

- Les conditions météo utilisées en prédiction sont des **normales climatologiques** (moyennes historiques), pas des prévisions météo réelles.
- Le modèle ne prédit pas les **événements exceptionnels** (grèves, incidents techniques majeurs).
- Les régions ayant peu de données historiques (< 24 mois) ont des intervalles de confiance plus larges.
- Précision indiquée (MAE ≈ 1.4%) correspond aux conditions normales hors rupture sociale.
