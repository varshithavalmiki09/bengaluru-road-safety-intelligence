# System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Data Layer"]
        R1["data/raw/ (4 Preserved BTP CSVs)"]
        P1["src/data/loader.py (Schema & Upload Validation)"]
        C1["src/preprocessing/cleaner.py (Cleaning & Reconciliation)"]
        I1["src/preprocessing/integrator.py (Exact Year Join)"]
        F1["src/features/engineering.py (Profiles & Leakage-Free Lags)"]
        PD["data/processed/ (Cleaned CSVs & Audit JSONs)"]
    end

    subgraph Analytics["2. Analytics, Geospatial & ML Layer"]
        EDA["src/analysis/eda.py (eda_summary.json)"]
        VIZ["src/visualization/plots.py (11 PNG Figures)"]
        GEO["src/geospatial/spatial_clustering.py (Haversine DBSCAN)"]
        ML["src/models/train_all.py (Models A, C, D, E)"]
        MOD["models/ (Joblib Pipelines & Evaluation JSON)"]
    end

    subgraph App["3. Serving & Presentation Layer"]
        ST["app.py + dashboard/views.py (6-Page Streamlit UI)"]
        API["src/api/main.py (Optional FastAPI REST Service)"]
        PDF["src/reports/report_generator.py (PDF/CSV Export)"]
    end

    subgraph QA["4. Quality & CI Layer"]
        TST["tests/test_pipeline.py (14 pytest Checks)"]
        CI[".github/workflows/tests.yml (GitHub Actions)"]
    end

    R1 --> P1 --> C1 --> I1 --> F1 --> PD
    PD --> EDA --> VIZ
    PD --> ML --> MOD
    PD --> GEO
    EDA --> ST
    MOD --> ST
    GEO --> ST
    EDA --> PDF --> ST
    MOD --> API
    PD --> API
    TST --> CI
```

## Key Design Principles
1. **Strict Separation of Concerns:** All data engineering, ML training, mapping, and plotting live in reusable `src/` modules — never embedded inside UI code.
2. **Reproducibility:** Fixed `RANDOM_SEED = 42` in `config.py`; persisted `joblib` pipelines and structured JSON reports.
3. **Safety & Transparency:** Raw files untouched; swapped filenames explicitly audited; missing cells preserved as `NaN`; zero fabricated coordinates.
4. **In-Memory User Upload Security:** Geocoded CSV uploads on Dashboard Page 4 are schema-validated (`<= 250,000` rows) and processed purely in memory.
