# Bengaluru Road Safety & Traffic Intelligence System

An end-to-end Data Science and Machine Learning platform for analyzing Bengaluru road crashes and traffic violations using geospatial analytics, predictive modeling, and interactive visualizations.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Folium](https://img.shields.io/badge/Geospatial-Folium%20%7C%20DBSCAN-77B829)](https://python-visualization.github.io/folium/)
[![CI](https://img.shields.io/badge/Tests-pytest%20(14%20checks)-22C55E?logo=pytest&logoColor=white)](.github/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5E9.svg)](LICENSE)

---

## 1. Overview

This portfolio project transforms four real, audited **Bengaluru Traffic Police (BTP)** city-level aggregate datasets into a reproducible, production-structured Data Science system spanning data engineering, statistical EDA, geospatial readiness & Haversine DBSCAN clustering, five ML workflows (classification, clustering, anomaly detection, and walk-forward forecasting), a 6-page interactive **Streamlit** dashboard, an optional **FastAPI** REST backend, PDF/CSV exports, automated `pytest` tests, and **GitHub Actions** CI.

> **Analytical Integrity Policy:** Zero fabricated data, zero synthetic crash coordinates, explicit missingness preservation, arithmetic reconciliation auditing, and non-causal correlation framing throughout.

---

## 2. Real-World Problem Statement

Rapid motorization and urban density make Bengaluru one of India's most demanding traffic environments. Evaluating road safety alongside major enforcement shifts — such as camera/ITMS automation, penalty revisions, and towing suspensions — requires carefully separating **recorded incident counts**, **reporting changes**, **concurrent policy shifts**, and **exposure-normalized risk**.

---

## 3. Project Objectives

1. Audit, clean, reconcile, and integrate real Bengaluru road crash and traffic enforcement CSVs without deleting raw records or silently imputing blanks as zero.
2. Quantify multi-year crash severity, fatality burden, enforcement channels, fine collection, offence concentration, and Drink & Drive seasonality.
3. Implement a reusable **Haversine DBSCAN** geospatial hotspot engine ready for geocoded incident CSVs without fabricating coordinates.
4. Train, evaluate, and persist leakage-free ML models with baseline comparisons and honest small-sample caveats.
5. Deliver an interactive smart-city dashboard, optional REST API, downloadable PDF/CSV reports, and automated tests.

---

## 4. Datasets & Source Links

All raw datasets are preserved untouched inside [`data/raw/`](data/raw/README.md) (~5.4 KB total, city-level public aggregates containing **no PII or restricted records**):

| Logical Dataset | Actual File in `data/raw/` | Records | Coverage | Key Attributes |
| :--- | :--- | :---: | :--- | :--- |
| **Road Crashes** | `cases and fines collected.csv` *(swapped filename)* | 19 rows | 2007–2025 | Fatal crashes, persons killed, non-fatal crashes, total |
| **Cases & Fines by Act** | `cases booked under MV act.csv` | 15 rows | 2011–2025 | M.V., K.P., Towing, K.T.C., Automation cases & INR fines |
| **Traffic Offences by Type** | `road crashes.csv` *(swapped filename)* | 41 rows | 2018–2025 | 40 offence categories + reported Total row |
| **Drink & Drive Monthly** | `drunk and drive.csv` | 13 rows | 2016–2018 | Jan–Dec monthly totals (2018: Jan–Feb only) + Total row |

- **Public Source References:** [Bengaluru Traffic Police (BTP)](https://btp.gov.in/) public annual accident & enforcement statistics and [Open Data Karnataka](https://data.karnataka.gov.in/).
- **Filename Audit:** Two downloaded CSVs had swapped filenames relative to their actual contents; both originals are preserved verbatim and mapped transparently in `config.py`.

---

## 5. Project Architecture

```mermaid
flowchart LR
    A["data/raw/\n(4 BTP CSVs)"] --> B["src/preprocessing/\nClean, Reconcile & Integrate"]
    B --> C["data/processed/\n& src/features/"]
    C --> D["src/analysis/eda.py\n& 11 PNG Figures"]
    C --> E["src/models/train_all.py\nModels A, C, D, E"]
    C --> F["src/geospatial/\nHaversine DBSCAN"]
    D --> G["6-Page Streamlit Dashboard\napp.py / dashboard/app.py"]
    E --> G
    F --> G
    E --> H["Optional FastAPI API\nsrc/api/main.py"]
    D --> I["PDF & CSV Reports\nsrc/reports/"]
```

Detailed diagram & design notes: [docs/architecture.md](docs/architecture.md).

---

## 6. Folder Structure

```text
bengaluru-road-safety-intelligence/
├── .github/workflows/tests.yml       # GitHub Actions CI (compile check + pytest)
├── data/
│   ├── raw/                          # Untouched original BTP CSVs + README.md
│   ├── processed/                    # Cleaned, integrated, profiled CSVs & audit JSONs
│   └── external/                     # Reserved for future geocoded/exposure datasets
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_geospatial_analysis.ipynb
│   ├── 05_machine_learning.ipynb
│   └── 06_model_evaluation.ipynb
├── src/
│   ├── data/                         # Raw loader & CSV upload validator
│   ├── preprocessing/                # Cleaning, reconciliation & year-level integration
│   ├── features/                     # Offence behavioral profiles & lag features
│   ├── analysis/                     # Quantitative EDA summary engine
│   ├── geospatial/                   # Haversine DBSCAN & Bengaluru reference map
│   ├── models/                       # Reproducible ML suite (Models A, C, D, E)
│   ├── visualization/                # Publication-grade Matplotlib/Seaborn figures
│   ├── reports/                      # PDF executive report builder (fpdf2)
│   └── api/                          # Optional FastAPI REST service
├── dashboard/
│   ├── app.py                        # Alternate Streamlit entrypoint (wraps root app.py)
│   ├── ui.py                         # Smart-city CSS theme, KPI cards & cached loaders
│   └── views.py                      # 6 modular interactive dashboard pages
├── models/                           # Persisted joblib pipelines & ml_evaluation_report.json
├── reports/
│   ├── figures/                      # 11 generated EDA & ML PNG visualizations
│   ├── model_evaluation/             # Model evaluation index
│   ├── exports/                      # Executive PDF report
│   └── project_report.md             # Full 16-section Data Science report
├── tests/                            # 14 automated pytest validation checks
├── docs/                             # Architecture, methodology, data dictionary, guides
├── app.py                            # Primary Streamlit entry point
├── config.py                         # Central paths, constants & raw file mapping
├── requirements.txt                  # Pinned compatible dependencies
├── .env.example                      # Safe configuration template (no secrets)
├── .gitignore                        # Secret, cache, temp & private data exclusions
├── LICENSE                           # MIT License
└── README.md
```

---

## 7. Technologies Used

- **Data Engineering & Stats:** Python 3.12, Pandas, NumPy, SciPy, Statsmodels
- **Machine Learning:** scikit-learn, XGBoost, Joblib
- **Geospatial:** Folium, streamlit-folium, GeoPandas
- **Visualization & UI:** Matplotlib, Seaborn, Plotly, Streamlit, fpdf2
- **API, Testing & CI:** FastAPI, Uvicorn, HTTPX, pytest, GitHub Actions

---

## 8. Data Preprocessing Methodology

- Standardized headers to `snake_case` with explicit `_inr` currency suffixes and stripped thousands commas from quoted crash values (`"7,469"`, `"8,426"`).
- **Zero blind deletions & zero silent imputations:** blank cells remain `NaN` with explicit flags (`ktc_reported`, `is_missing`).
- **Arithmetic reconciliation checks:**
  - Road Crashes: **0 mismatches** (`fatal + non_fatal == total` across all 19 years).
  - Cases & Fines (2022): component sum = `10,466,432` vs. reported `10,466,410` (**-22 case diff**).
  - Drink & Drive (2016): Jan–Dec sum = `58,928` vs. reported Total `59,028` (**+100 case diff**).
- Deterministic exact-`year` integration tables: `integrated_annual_2011_2025.csv` (15 rows) and `integrated_annual_2018_2025.csv` (8 rows).

See [docs/data_dictionary.md](docs/data_dictionary.md) and [docs/methodology.md](docs/methodology.md).

---

## 9. Key Exploratory Data Analysis Findings

- **102,925 recorded crashes (2007–2025)** causing **14,904 persons killed** (14,360 fatal; 88,565 non-fatal).
- Total crashes dropped **-41.9%** (8,426 → 4,893; Spearman ρ = `-0.80`, p = `4.5e-5`), **while fatal crashes dropped only -11.9%** (957 → 843), pushing fatality share from **11.4% to 17.2%** (Spearman ρ = `+0.81`, p = `3.0e-5`).
- **11.74 Crore (117.4M) traffic cases booked** and **INR 1,595.47 Cr** collected (2011–2025).
- **ITMS automation share** jumped from **4.7% (2011)** → **97.2% (2023)** → **87.8% (2025)**; avg fine/case rose **2.5×** (INR 145 → INR 369; INR 258.17 Cr in 2025).
- **Top 5 offences represent 81.2%** of all 6.86 Cr offence cases (2018–2025): Rider without Helmet (`35.6%`), Pillion without Helmet (`20.5%`), Wrong Parking (`11.8%`), Jumping Traffic Signal (`9.1%`), and Without Safety Belt (`4.2%`).
- **Monthly Drink & Drive (2016–2017)** peaked in **December** (avg 8,592; Dec 2017 = 10,517) and dipped in **May** (avg 3,248).

---

## 10. Visual Analytics Showcase (Actual Generated Figures)

### Road Crash Trends & Fatality Share (2007–2025)
![Bengaluru Annual Road Crashes](reports/figures/01_crashes_trend_2007_2025.png)

### Enforcement Channel Shift & Fine Collection (2011–2025)
![Enforcement Shift and Fines](reports/figures/03_enforcement_shift_and_fines.png)

### Top 12 Traffic Offences & Thematic Categories (2018–2025)
![Top Offences and Categories](reports/figures/04_top_offences_and_categories.png)

### K-Means Behavioural Segmentation (N=40 Offences)
![Offence Clusters PCA](reports/figures/10_model_c_offence_clusters.png)

### Walk-Forward Total Crash Forecast (2026–2028)
![Crash Forecast](reports/figures/11_model_e_crash_forecast.png)

> *Note on dashboard screenshots:* Live Streamlit UI screenshots have not yet been committed to `docs/screenshots/`; the five verified analytical figures above are generated directly from the cleaned datasets by `src/visualization/plots.py`.

---

## 11. Geospatial Analysis

The supplied datasets are **city-level annual/monthly aggregates** with no latitude/longitude, wards, or police station fields. Following strict scientific integrity, **no fake crash hotspot coordinates were invented**. Instead:
- [`src/geospatial/spatial_clustering.py`](src/geospatial/spatial_clustering.py) provides a complete, unit-tested **Haversine DBSCAN engine**, Bengaluru bounding-box validator (`12.75–13.20°N, 77.40–77.80°E`), auto-`eps` k-distance estimator, and Folium HeatMap builder.
- **Dashboard Page 4** displays an honest Bengaluru city-level reference map plus a **live CSV uploader** that clusters any user-supplied geocoded Bengaluru dataset in-memory.

---

## 12. Machine Learning Methodology & Evaluation Results (Actual Metrics)

| Model | Task | Validation | Best Model | Verified Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **Model A** | Annual fatality-share increase direction (`N=17`, lag-only) | LOOCV | **Logistic Regression** | Accuracy **0.765**, Macro-F1 **0.717**, ROC-AUC **0.683** *(vs. Dummy Macro-F1 0.414; RF 0.320; XGBoost 0.370)* |
| **Model B** | Geospatial DBSCAN hotspot detection | Unit-test fixture | Haversine DBSCAN | Pipeline ready; awaits geocoded CSV |
| **Model C** | Traffic offence segmentation (`N=40`) | Silhouette (`k=2..6`) | **K-Means (`k=4`)** | Silhouette **0.379** *(Dominant Automated Core = 77.0% of all cases)* |
| **Model C2** | Enforcement regime clustering (`N=15` yrs) | Silhouette | **K-Means (`k=3`)** | Silhouette **0.446** *(Manual 2011 → Hybrid 2012–19 → ITMS 2020–25)* |
| **Model D** | Anomaly detection (unusual shifts/spikes) | Unsupervised | **Isolation Forest + MAD Z** | Flagged years **2016, 2017, 2025**; **12** offence-year shifts; **6** D&D months |
| **Model E** | Total crashes forecast (test: `2022–2025`) | Walk-forward CV | **Ridge (Lags 1–2)** | MAE **388.8**, RMSE **577.8**, MAPE **8.31%** *(vs. Naive MAE 522.5)* |
| **Model E** | Fatal crashes forecast (test: `2022–2025`) | Walk-forward CV | **Naive (Last Value)** | MAE **75.0**, RMSE **93.4**, MAPE **9.18%** |
| **Model E** | Persons killed forecast (test: `2022–2025`) | Walk-forward CV | **Naive (Last Value)** | MAE **72.0**, RMSE **91.5**, MAPE **8.52%** |

Full metrics JSON: [`models/ml_evaluation_report.json`](models/ml_evaluation_report.json).

---

## 13. Quick Start & Installation

```bash
git clone https://github.com/varshithavalmiki09/bengaluru-road-safety-intelligence.git
cd bengaluru-road-safety-intelligence

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Full Data Pipeline & Model Training
```bash
python -m src.preprocessing.cleaner
python -m src.preprocessing.integrator
python -m src.features.engineering
python -m src.analysis.eda
python -m src.models.train_all
python -m src.visualization.plots
python -m src.reports.report_generator
```

### Run the Interactive Dashboard
```bash
streamlit run app.py
# Or using the alternate entrypoint inside dashboard/:
streamlit run dashboard/app.py
```

### Run the Optional FastAPI Backend
```bash
uvicorn src.api.main:app --reload
# Open interactive API docs at http://127.0.0.1:8000/docs
```

### Run Automated Tests
```bash
pytest -v
```

---

## 14. Deployment

See [docs/deployment_guide.md](docs/deployment_guide.md) for **Streamlit Community Cloud** (`app.py`, Python 3.12) and **FastAPI** (`uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`) instructions.

---

## 15. Limitations

- City-level aggregates only: no individual crash records, coordinates, police stations, wards, road geometry, vehicle types, or sub-daily timestamps.
- No traffic exposure denominator (vehicle registrations, VKT, population) inside the supplied CSVs — counts represent **recorded totals**, not exposure-normalized risk.
- Annual correlations between enforcement and crash totals are **strictly non-causal**.
- Small annual sample sizes (`N=15–19`) create high CV variance and wide forecast prediction intervals; Model A is an exploratory portfolio benchmark, not a production classifier.
- Statistical anomalies reflect unusual shifts in recorded/enforcement figures, not confirmed illegal activity.

---

## 16. Future Improvements

- Integrate geocoded Bengaluru crash & violation datasets (`lat`/`lon`, timestamp, vehicle class) into the existing Haversine DBSCAN pipeline.
- Incorporate VAHAN vehicle registration & road-length denominators for true exposure-adjusted risk scoring.
- Capture live Streamlit dashboard screenshots inside `docs/screenshots/`.
- Add automated scheduled data refresh and ruff/flake8 linting in GitHub Actions.

---

## 17. Author & Contact

**Hima Varshitha** (`@varshithavalmiki09`)  
- GitHub: [https://github.com/varshithavalmiki09](https://github.com/varshithavalmiki09)  
- Email: varshithaobulesu09@gmail.com  

---

*Released under the [MIT License](LICENSE).*
