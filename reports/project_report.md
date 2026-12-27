# Bengaluru Road Safety & Traffic Intelligence System — Final Project Report

## 1. Project Abstract
This project delivers an end-to-end, reproducible Data Science and analytics platform examining Bengaluru's recorded road crashes (2007–2025), traffic enforcement volumes and fines (2011–2025), offence-level violation breakdowns (2018–2025), and monthly drink-and-drive enforcement seasonality (2016–2018). Built strictly from four preserved Bengaluru Traffic Police summary datasets, the system integrates data engineering, arithmetic reconciliation, exploratory analysis, a validated Haversine DBSCAN geospatial module, five machine learning workflows (classification, clustering, anomaly detection, and walk-forward forecasting), a 6-page interactive Streamlit dashboard, an optional FastAPI backend, automated pytest validation, and downloadable PDF/CSV reports.

## 2. Problem Statement
Rapid urbanization and motorization make Bengaluru one of India's most complex traffic environments. Evaluating road safety trends alongside major enforcement transformations — such as camera/ITMS automation, penalty revisions, and towing suspensions — requires rigorous separation between *observed recorded counts*, *reporting artifacts*, *concurrent policy shifts*, and *actual causal risk*.

## 3. Motivation
Many public traffic analytics projects fabricate synthetic GPS pins, ignore missingness semantics, or conflate correlations with causation. This project demonstrates production-grade analytical integrity: inspecting real raw files first, preserving originals, documenting anomalies honestly, and delivering the strongest scientifically valid modeling alternatives.

## 4. Objectives
1. Audit, clean, reconcile, and temporally integrate four real Bengaluru traffic datasets without data fabrication.
2. Quantify multi-decade trends in crash severity, fatality burden, enforcement channels, fine collection, and offence concentration.
3. Build a validated geospatial DBSCAN engine ready for geocoded incident datasets without inventing coordinates.
4. Train, evaluate, and persist reproducible ML models with strict leakage prevention and baseline comparisons.
5. Deploy a responsive, interactive smart-city dashboard and REST API backed by automated tests.

## 5. Dataset Descriptions
- **Road Crashes (2007–2025, 19 rows):** Annual fatal crashes, persons killed, non-fatal crashes, and total crashes *(raw filename swapped with offences file)*.
- **Enforcement Cases & Fines by Act (2011–2025, 15 rows):** Annual M.V. Act, K.P. Act, Towing, K.T.C. Act, Automation cases and INR fines.
- **Traffic Offences by Type (2018–2025, 40 offences + Total row):** Annual case counts across 40 violation types grouped into 8 thematic safety categories.
- **Drink & Drive Monthly (2016–2018, 12 months + Total row):** Monthly enforcement totals (26 observed months; Mar–Dec 2018 are `NA`).

## 6. Data Preprocessing & Integration
- Preserved raw files untouched in `data/raw/`.
- Stripped thousands commas from quoted crash counts; standardized all headers to `snake_case`.
- Preserved blank cells as `NaN` with explicit indicators (`ktc_reported`, `is_missing`) rather than assuming zero.
- Verified arithmetic totals, uncovering a 2022 MV Act component diff of `-22` cases and a 2016 Drink & Drive sum diff of `+100` cases.
- Built deterministic year-level integrated tables (`2011–2025` and `2018–2025`) with zero fabricated spatial keys.

## 7. Exploratory Data Analysis
- **Crash Burden (2007–2025):** 102,925 total crashes, 14,360 fatal crashes, 14,904 deaths. Total crashes fell **-41.9%** (8,426 → 4,893), whereas fatal crashes fell only **-11.9%** (957 → 843). Fatality share rose from **11.4% to 17.2%** (Spearman ρ = +0.81, p < 0.0001).
- **Enforcement Transformation (2011–2025):** 11.74 Cr total cases booked; INR 1,595.47 Cr collected. Automation share rose from **4.7% (2011)** to **97.2% (2023)** and **87.8% (2025)**. Average fine/case rose **2.5×** (INR 145 → INR 369).
- **Offence Concentration (2018–2025):** Top 5 offences represent **81.2%** of all 6.86 Cr cases (Rider without Helmet 35.6%, Pillion without Helmet 20.5%, Wrong Parking 11.8%, Jumping Traffic Signal 9.1%, Without Safety Belt 4.2%).
- **Seasonality:** Drink & Drive cases (2016–2017) peaked in December (avg 8,592; Dec 2017 = 10,517) and dipped in May (avg 3,248).

## 8. Geospatial Analysis
Because the supplied CSVs contain city-level aggregates with no coordinates, wards, or police station fields, no crash pins were invented. Instead, `src/geospatial/spatial_clustering.py` implements:
1. Coordinate validation against Bengaluru bounding box (`12.75–13.20°N, 77.40–77.80°E`).
2. Auto-`eps` k-distance elbow estimation (90th percentile heuristic).
3. Haversine-metric DBSCAN spatial clustering with Folium HeatMap layers, exposed live via Dashboard Page 4 CSV uploader and verified via automated unit tests.

## 9. Machine Learning Methodology
- **Model A (Annual Severity-Share Classification):** Predicts whether fatality share increases YoY using strictly backward-looking lag features (`N=17`), evaluated via LOOCV against a `DummyClassifier` baseline.
- **Model C (Offence & Regime Segmentation):** K-Means (`k=4`, silhouette `0.379`) on standardized 2018–2025 offence profiles + PCA 2D projection; plus 3-era enforcement regime clustering (`k=3`, silhouette `0.446`).
- **Model D (Anomaly Detection):** Unsupervised Isolation Forest and Robust MAD Z-Score flagging unusual annual shocks, offence YoY shifts, and monthly D&D extremes.
- **Model E (Forecasting):** Expanding-window walk-forward CV across 6 models (Naive, Drift, Moving Avg, Linear Trend, Holt Linear, Ridge lags 1–2) evaluated on MAE, RMSE, and MAPE with residual-based approximate 95% intervals.

## 10. Model Evaluation Results
- **Model A (LOOCV, N=17):** Logistic Regression (**Accuracy 0.765, Macro-F1 0.717, ROC-AUC 0.683**) outperformed Dummy (Macro-F1 0.414), Decision Tree (0.636), XGBoost (0.370), and Random Forest (0.320) — demonstrating why regularized linear models beat high-capacity trees on small N.
- **Model C:** 4 interpretable offence clusters (Dominant Automated Core = 77.0% share across 4 offences; Steeply Declining = 21 offences; Growing/Resilient = `Without Safety belt`; 2023-Unreported/Manual-Sensitive = 14 offences).
- **Model D:** Flagged annual anomalies **2016, 2017, 2025**; 12 offence-year shifts (including `HTV prohibited 2025`, `Others 2025`, `Without Safety belt 2023`); and 6 monthly D&D extremes.
- **Model E (2022–2025 walk-forward):** `Ridge (Lags 1–2)` led Total Crashes (MAE **388.8**, RMSE **577.8**, MAPE **8.31%**), while `Naive` led Fatal Crashes (MAE **75.0**, MAPE **9.18%**) and Persons Killed (MAE **72.0**, MAPE **8.52%**).

## 11. Results & Findings
1. Non-fatal crash declines explain most of Bengaluru's headline crash reduction; fatal crashes remain stubbornly near 840–880/year post-COVID.
2. ITMS camera automation shifted enforcement volume toward helmet, wrong-parking, signal-jumping, and seatbelt detection while manual offences declined or went unreported.
3. Fine collection jumped sharply in 2025 (INR 258.17 Cr, INR 369/case), warranting separate policy/arrears verification rather than causal attribution.

## 12. Dashboard & API Explanation
- **6-Page Streamlit Dashboard (`app.py`):** Executive Overview, Accident Analytics, Traffic Violation Analytics, Geospatial Intelligence (with live DBSCAN uploader), Machine Learning, and Insights & Reports (PDF/CSV downloads).
- **Optional FastAPI Backend (`src/api/main.py`):** Exposes `/health`, `/summary`, `/crashes`, `/violations`, `/offences`, `/models/metrics`, `/anomalies`, and `/forecast`.

## 13. Limitations
- City-level aggregated tables lack incident coordinates, police stations, road geometry, vehicle types, and hourly timestamps.
- No traffic exposure denominator (vehicle registrations, VKT, population) exists in the files.
- Observational annual correlations are strictly non-causal and confounded by automation rollout and COVID-19.
- Small sample sizes (`N=15–19` years) yield wide prediction intervals and high CV variance.

## 14. Future Scope
- Integrate geocoded BTP/open-data crash records (lat/lon, time-of-day, vehicle class) into the already-built Haversine DBSCAN pipeline.
- Normalize crash counts by VAHAN vehicle registrations and road-network length for true exposure-adjusted risk mapping.
- Add automated scheduled data refresh and CI/CD test checks via GitHub Actions.

## 15. Conclusion
This project transforms four compact, imperfect real-world Bengaluru traffic datasets into an auditable, scientifically honest, full-stack Data Science portfolio system demonstrating engineering discipline, statistical rigor, reproducible ML, and clear stakeholder communication.

## 16. References
1. Bengaluru Traffic Police (BTP) — Published Annual Road Accident & Traffic Enforcement Summary Tables (2007–2025).
2. Scikit-learn Documentation — LeaveOneOut, KMeans, IsolationForest, Ridge.
3. Statsmodels Documentation — Holt's Linear Trend Exponential Smoothing.
4. Folium & Leaflet Documentation — Interactive Geospatial Density HeatMaps.
