"""Programmatically build and execute all 6 portfolio Jupyter notebooks cleanly."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import nbformat as nbf
from config import NOTEBOOKS_DIR


def _make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def build_notebooks():
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    setup_code = """import sys
from pathlib import Path
ROOT = Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import RAW_FILES, PROCESSED_FILES, MODELS_DIR, REPORTS_DIR, FIGURES_DIR
from src.utils import load_json
pd.set_option('display.max_columns', 30)
"""

    specs = {
        "01_data_understanding.ipynb": [
            nbf.v4.new_markdown_cell("# 01 — Data Understanding & Structural Audit\n\nInspects all 4 actual Bengaluru Traffic Police summary CSVs preserved untouched in `data/raw/`, documents swapped filenames, missingness, duplicates, and feasibility limits."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""from src.data.loader import load_all_raw_datasets, inspect_raw_datasets
raw = load_all_raw_datasets()
inv = inspect_raw_datasets(raw)
for k, v in inv.items():
    print(f"\\n=== {k}: {v['logical_name']} ({v['raw_filename']}) ===")
    print(f"Shape: {v['rows']} x {v['columns']} | Missing cells: {v['missing_cells_total']} | Dupes: {v['exact_duplicate_rows']}")
    print(f"Coords: {v['has_coordinates']} | Locations: {v['has_location_names']} | Sub-daily time: {v['has_sub_daily_time']}")
    print(f"Note: {v['note']}")
    display(raw[k].head(5))"""),
        ],
        "02_data_cleaning.ipynb": [
            nbf.v4.new_markdown_cell("# 02 — Data Cleaning, Reconciliation & Temporal Integration\n\nRuns the auditable preprocessing pipeline without blind deletion or silent zero-filling of missing cells."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""from src.preprocessing.cleaner import run_cleaning_pipeline
from src.preprocessing.integrator import build_integrated_datasets
q_report = run_cleaning_pipeline()
i_report = build_integrated_datasets()
print('Road Crashes arithmetic mismatches:', q_report['cleaning_reports']['road_crashes']['arithmetic_mismatches'])
print('KTC missing years preserved as NaN:', q_report['cleaning_reports']['cases_and_fines']['ktc_missing_years'])
print('Drink & Drive 2016 sum reconciliation:', q_report['cleaning_reports']['drink_and_drive']['reconciliation_vs_reported_total'])
print('Case sum discrepancies (MV table):', q_report['cleaning_reports']['cases_and_fines']['case_sum_discrepancies'])"""),
            nbf.v4.new_code_cell("""int_df = pd.read_csv(PROCESSED_FILES['integrated_annual'])
display(int_df[['year', 'total_accidents', 'fatal_accidents', 'persons_killed', 'fatality_share_pct', 'total_cases_booked', 'automation_case_share_pct', 'total_fine_crores_inr']].head(15))"""),
        ],
        "03_exploratory_analysis.ipynb": [
            nbf.v4.new_markdown_cell("# 03 — Exploratory Data Analysis\n\nVisualizes crash trends (2007–2025), enforcement automation shift (2011–2025), 40 traffic offence categories (2018–2025), monthly Drink & Drive seasonality, and non-causal correlations."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""eda = load_json(REPORTS_DIR / 'eda_summary.json')
for i, f in enumerate(eda['key_findings'], 1):
    print(f"{i}. {f}")"""),
            nbf.v4.new_code_cell("""from IPython.display import Image, display
for name in ['01_crashes_trend_2007_2025.png', '03_enforcement_shift_and_fines.png', '04_top_offences_and_categories.png', '05_offences_heatmap_2018_2025.png', '06_drink_drive_monthly_2016_2018.png', '07_correlation_heatmap_non_causal.png']:
    display(Image(filename=str(FIGURES_DIR / name)))"""),
        ],
        "04_geospatial_analysis.ipynb": [
            nbf.v4.new_markdown_cell("# 04 — Geospatial Analysis & DBSCAN Readiness\n\nExplains why supplied city-level aggregates cannot be plotted as crash hotspot pins (no fabricated coordinates!), and demonstrates the validated Haversine DBSCAN clustering engine."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""from src.geospatial.spatial_clustering import build_bengaluru_context_map, validate_coordinates
from config import BENGALURU_CENTER, BENGALURU_BBOX
print('Bengaluru centroid:', BENGALURU_CENTER)
print('Validation bbox:', BENGALURU_BBOX)
print('Raw datasets contain coordinates? False (city-level aggregates only).')
m = build_bengaluru_context_map()
m"""),
        ],
        "05_machine_learning.ipynb": [
            nbf.v4.new_markdown_cell("# 05 — Machine Learning Pipeline (Models A, C, D, E)\n\nExecutes reproducible severity-share classification (LOOCV), K-Means offence/regime segmentation, Isolation Forest anomaly detection, and chronological walk-forward forecasting."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""ml = load_json(MODELS_DIR / 'ml_evaluation_report.json')
print('Best Model A (LOOCV, N=17):', ml['model_a_severity_classification']['best_model'])
display(pd.DataFrame(ml['model_a_severity_classification']['models']).T[['accuracy','macro_f1','precision_macro','recall_macro','roc_auc']])
print('\\nModel C Offence Clustering:', ml['model_c_segmentation']['offence_segmentation']['chosen_k'], 'clusters | silhouette =', ml['model_c_segmentation']['offence_segmentation']['chosen_silhouette'])
display(pd.DataFrame(ml['model_c_segmentation']['offence_segmentation']['clusters']))"""),
        ],
        "06_model_evaluation.ipynb": [
            nbf.v4.new_markdown_cell("# 06 — Model Evaluation, Diagnostics & Limitations\n\nReviews anomaly flags, walk-forward forecasting MAE/RMSE/MAPE, saved plots, and critical caveats."),
            nbf.v4.new_code_cell(setup_code),
            nbf.v4.new_code_cell("""ml = load_json(MODELS_DIR / 'ml_evaluation_report.json')
for target in ['total_accidents', 'fatal_accidents', 'persons_killed', 'total_cases_booked']:
    info = ml['model_e_forecasting'][target]
    print(f"\\n=== Forecast Target: {target} (Best: {info['best_model']}) ===")
    display(pd.DataFrame({k: {'MAE': v['mae'], 'RMSE': v['rmse'], 'MAPE%': v['mape_pct']} for k, v in info['models'].items()}).T.sort_values('MAE'))
display(pd.read_csv(MODELS_DIR / 'detected_anomalies.csv').head(15))"""),
            nbf.v4.new_code_cell("""from IPython.display import Image, display
for name in ['09_model_a_classification.png', '10_model_c_offence_clusters.png', '11_model_e_crash_forecast.png']:
    display(Image(filename=str(FIGURES_DIR / name)))"""),
        ],
    }

    for fname, cells in specs.items():
        nb = _make_nb(cells)
        out = NOTEBOOKS_DIR / fname
        with open(out, "w", encoding="utf-8") as fh:
            nbf.write(nb, fh)
        print(f"Created notebook: {out.name}")


if __name__ == "__main__":
    build_notebooks()
