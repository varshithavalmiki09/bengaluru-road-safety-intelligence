# Processed Datasets (`data/processed/`)

Generated deterministically by running:

```bash
python -m src.preprocessing.cleaner
python -m src.preprocessing.integrator
python -m src.features.engineering
```

## Outputs

| File | Description |
| :--- | :--- |
| `crashes_annual_clean.csv` | 19 rows (2007–2025): fatal, non-fatal, killed, total, fatality share %, YoY %, period & IQR flags |
| `cases_fines_annual_clean.csv` | 15 rows (2011–2025): act-level cases & INR fines, `ktc_reported` flag, automation share, avg fine/case |
| `offences_wide_clean.csv` | 40 offence rows × 2018–2025 matrix + thematic safety category |
| `offences_long_clean.csv` | 320 tidy offence-year rows with share %, rank, YoY %, `is_missing` flag |
| `drink_drive_monthly_clean.csv` | 36 monthly rows (2016–2018; 26 observed, 10 `NA`), season label & IQR flags |
| `drink_drive_annual_clean.csv` | Annual summary of monthly D&D data with `is_complete_year` indicator |
| `integrated_annual_2011_2025.csv` | Exact `year` join of crashes + enforcement + offence totals + D&D context |
| `integrated_annual_2018_2025.csv` | Enriched 8-year join with 8 thematic categories & 10 safety-critical offences |
| `offence_feature_profiles.csv` | 40-row behavioral matrix used for K-Means segmentation |
| `offence_clusters.csv` | 40 offences annotated with K-Means cluster ID, label, and PCA coordinates |
| `enforcement_regimes.csv` | 15 years grouped into 3 enforcement eras (Manual, Hybrid, ITMS Automation) |
| `data_quality_report.json` | Machine-readable cleaning audit & arithmetic reconciliation results |
| `integration_report.json` | Join-key audit, coverage matrix & non-causal correlations |

See [docs/data_dictionary.md](../../docs/data_dictionary.md) for column-level definitions.
