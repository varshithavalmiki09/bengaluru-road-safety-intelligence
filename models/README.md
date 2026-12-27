# Trained Models & Artifacts (`models/`)

Generated deterministically by:

```bash
python -m src.models.train_all
```

| Artifact | Purpose | Size |
| :--- | :--- | :---: |
| `model_a_severity_classifier.joblib` | Fitted `LogisticRegression` pipeline (Model A, LOOCV winner, Macro-F1 **0.717**) | ~2.5 KB |
| `model_c_offence_kmeans.joblib` | StandardScaler + Imputer + K-Means (`k=4`) + PCA pipeline for offence segmentation | ~3.4 KB |
| `model_d_iforest_annual.joblib` | Isolation Forest fitted on annual integrated series (2011–2025) | ~374 KB |
| `model_d_iforest_offences.joblib` | Isolation Forest fitted on valid offence-year YoY shift rows | ~1.9 MB |
| `ml_evaluation_report.json` | Complete structured metrics across Models A–E | ~27 KB |
| `annual_anomaly_scores.csv` | Annual anomaly scores & MAD Z-scores (2011–2025) | ~10 KB |
| `detected_anomalies.csv` | Combined flagged anomalies table across all 3 series | ~2.8 KB |
| `crash_forecast_results.csv` | Actual crash totals + 3-year projections with 95% intervals | ~0.9 KB |

> All artifacts are well below GitHub's file size limits (total ~2.3 MB). No private or PII data is stored inside any serialized model.
