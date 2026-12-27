# Portfolio, Resume & Technical Interview Kit

## Resume-Ready Bullet Points (Copy-Paste)

**Bengaluru Road Safety & Traffic Intelligence System** | *Python, Pandas, Scikit-learn, XGBoost, Plotly, Folium, Streamlit, FastAPI, pytest*
- Engineered an end-to-end analytics & ML pipeline over 19 years of actual Bengaluru road crash data (2007–2025, 102,925 crashes) and 15 years of traffic enforcement records (11.74 Cr cases, INR 1,595 Cr fines), preserving raw data, flagging swapped source filenames, and reconciling arithmetic discrepancies.
- Uncovered key structural insights: total crashes fell 41.9% while fatal crashes dropped only 11.9% (pushing fatality share from 11.4% to 17.2%, Spearman ρ = 0.81, p < 0.0001), alongside an ITMS automation surge from 4.7% (2011) to 97.2% (2023).
- Built and validated ML suite (LOOCV severity-share classifier: Logistic Regression **0.717 macro-F1 vs. 0.414 baseline**; K-Means offence segmentation: `k=4`, silhouette **0.379**; Isolation Forest anomaly detection; expanding walk-forward crash forecasting: Ridge **8.31% MAPE**).
- Developed a 6-page interactive **Streamlit** dashboard with live PDF/CSV exports, a reusable **Haversine DBSCAN** geospatial uploader, an optional **FastAPI** REST backend, and an automated **pytest** validation suite.

---

## GitHub Repository Description
> End-to-end Data Science & ML system analyzing Bengaluru road crashes (2007–2025), traffic enforcement (2011–2025), and 40 offence categories (2018–2025) — featuring auditable preprocessing, K-Means segmentation, anomaly detection, walk-forward forecasting, a Haversine DBSCAN geospatial engine, 6-page Streamlit dashboard, FastAPI backend, and pytest suite. Zero fabricated data.

---

## Top Technical Interview Questions & Strong Answers

**Q1: Why didn't you plot a Bengaluru crash hotspot map on the provided data?**
> "None of the four source CSVs contained coordinates, wards, or police stations. Inventing fake points would destroy analytical credibility. Instead, I built an honest city-level context map, documented the schema gap, and engineered a reusable Haversine DBSCAN clustering engine with Bengaluru bounding-box validation and an interactive CSV uploader so genuine geocoded data works immediately."

**Q2: Why did Logistic Regression beat XGBoost and Random Forest on Model A?**
> "Because after lag engineering we only had N=17 annual observations. High-capacity tree ensembles severely overfit tiny tabular datasets and collapse toward the majority class, whereas L2-regularized Logistic Regression with balanced class weights generalized far better under LOOCV (0.717 macro-F1 vs. 0.414 dummy baseline)."

**Q3: How did you prevent data leakage?**
> "All features for Model A use strictly backward-looking lags (`shift(1)`, `shift(2)`), the target compares each year's fatality share to the *prior* year (no peeking at full-series medians), and forecasting uses expanding-window chronological walk-forward validation where future years are never visible during training."

**Q4: What data quality surprises did you catch?**
> "Two raw CSVs had swapped filenames; I preserved originals and mapped them in `config.py`. Blank K.T.C. Act and 2023/2025 manual offence cells were preserved as `NaN` rather than coerced to 0. Arithmetic reconciliation caught a 22-case mismatch in 2022 MV Act totals and a 100-case mismatch in 2016 monthly Drink & Drive totals."

---

## 5-Minute Presentation Outline

1. **0:00–0:45 | Problem & Data Audit:** Introduce Bengaluru's safety challenge, show the 4 actual datasets, highlight the swapped-filename & non-fabrication integrity policy.
2. **0:45–1:45 | Core EDA Insights:** Walk through the -41.9% crash drop vs rising 17.2% fatality share, plus the ITMS automation boom (4.7% → 97.2%) and 81.2% top-5 offence concentration.
3. **1:45–2:45 | Live Dashboard Tour:** Demo Executive Overview, Accident Analytics filters, 40-Offence K-Means clusters, and Geospatial DBSCAN CSV uploader.
4. **2:45–4:00 | ML Rigor & Honest Evaluation:** Explain LOOCV Logistic Regression vs XGBoost on small N, Isolation Forest flagging 2016/2017/2025, and walk-forward forecasting (8.31% MAPE with Ridge lags).
5. **4:00–5:00 | Engineering & Next Steps:** Mention FastAPI, pytest suite, PDF export, limitations (no exposure denominator/coordinates), and roadmap to geocoded VAHAN-normalized risk modeling.
