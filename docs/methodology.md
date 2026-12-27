# Analytical & Machine Learning Methodology

## 1. Data Preprocessing Policy
- **Raw Preservation:** Original CSV files in `data/raw/` are read-only and never modified.
- **No Blind Deletion:** Every annual row and offence row is retained; outliers are *flagged* (`IQR 1.5×`) rather than deleted.
- **No Silent Zero-Imputation:** Blank cells represent unreported categories (e.g., K.T.C. Act in 2011–2012 & 2019–2020; 13 offences in 2023 and 13 in 2025; Mar–Dec 2018 Drink & Drive). They remain `NaN` with explicit boolean flags.
- **Arithmetic Reconciliation:** Every summary total is cross-checked against its component sum. Discrepancies (2022 MV Act `-22` cases; 2016 Drink & Drive `+100` cases; MV vs. Offences scope gap) are preserved and documented transparently.

## 2. Exploratory & Correlation Framing
- Trend significance tested with **Spearman rank correlation (`ρ`)** to avoid linearity/normality assumptions on small annual series.
- **Non-Causal Disclaimer:** Annual correlations between traffic enforcement/fines and crash counts reflect concurrent trends (ITMS rollout, penalty revisions, COVID-19 restrictions) and **must not** be interpreted as causation.
- **Counts vs. Risk:** Without vehicle registration, population, or VKT exposure denominators, raw crash figures represent *recorded incidents*, not exposure-normalized risk.

## 3. Geospatial Methodology
- Because supplied files contain city-level aggregates with no coordinates, no fake crash pins are rendered.
- `src/geospatial/spatial_clustering.py` implements **Haversine-metric DBSCAN** with `ball_tree`, Bengaluru bounding-box validation (`12.75–13.20° N, 77.40–77.80° E`), and a 90th-percentile k-distance `eps` estimator — ready for any genuine geocoded CSV.

## 4. Machine Learning Validation Design
- **Model A (Annual Fatality-Share Direction, `N=17`):** Strictly backward-looking lag features (`shift(1)`, `shift(2)`). Target defined causally as `fatality_share_pct > lag1_fatality_share_pct`. Evaluated with **Leave-One-Out Cross-Validation (LOOCV)** against a `DummyClassifier` baseline, prioritizing **Macro-F1** and per-class recall.
- **Model C (K-Means + PCA):** Standardized features (`StandardScaler`), `k` evaluated across `2..6` via **Silhouette Score** and inertia elbow.
- **Model D (Anomaly Detection):** **Isolation Forest** (`contamination=0.20` annual, `0.05` offence-year YoY) combined with **Robust MAD Z-Score** (`|z| >= 2.0`).
- **Model E (Forecasting):** Expanding-window **1-step-ahead chronological walk-forward CV** over `2022–2025` (or `2023–2025` for cases booked), comparing Naive, Drift, 3-yr Moving Avg, Linear Trend, Holt's Linear Trend, and Ridge (Lags 1–2) using **MAE, RMSE, and MAPE**, with residual-based approximate 95% intervals (`± 1.96 × σ × √h`).
