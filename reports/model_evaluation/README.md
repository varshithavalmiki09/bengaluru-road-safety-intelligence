# Model Evaluation Outputs (`reports/model_evaluation/`)

Model evaluation metrics and visual diagnostics are stored at:

- **Structured Metrics JSON:** [../../models/ml_evaluation_report.json](../../models/ml_evaluation_report.json)
- **Model A (Classification LOOCV & Confusion Matrix):** [../figures/09_model_a_classification.png](../figures/09_model_a_classification.png)
- **Model C (K-Means + PCA Offence Clusters):** [../figures/10_model_c_offence_clusters.png](../figures/10_model_c_offence_clusters.png)
- **Model E (Walk-Forward Crash Forecast):** [../figures/11_model_e_crash_forecast.png](../figures/11_model_e_crash_forecast.png)
- **Full Written Evaluation:** [../project_report.md](../project_report.md) and [../../docs/methodology.md](../../docs/methodology.md)

### Summary (Actual Computed Metrics Only)
- **Model A (`N=17`, LOOCV):** Logistic Regression — Accuracy `0.7647`, Macro-F1 `0.7167`, ROC-AUC `0.6833` (vs. Dummy baseline Macro-F1 `0.4138`).
- **Model C (`N=40` offences):** K-Means (`k=4`) — Silhouette `0.3786`.
- **Model C2 (`N=15` years):** K-Means (`k=3`) — Silhouette `0.4463`.
- **Model D:** Isolation Forest flagged annual shocks `2016`, `2017`, `2025`, `12` offence-year YoY shifts, and `6` monthly Drink & Drive extremes.
- **Model E (Walk-Forward `2022–2025`):** Total Crashes best = `Ridge (Lags 1–2)` (`MAE 388.78`, `RMSE 577.79`, `MAPE 8.31%`); Fatal Crashes best = `Naive` (`MAE 75.00`, `MAPE 9.18%`).
