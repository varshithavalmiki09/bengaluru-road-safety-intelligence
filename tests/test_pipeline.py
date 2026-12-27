"""Comprehensive test suite covering data loading, cleaning, geospatial validation,
integration, feature engineering, ML artifacts, FastAPI endpoints, exports, and error handling.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config import MODELS_DIR, PROCESSED_FILES, RAW_FILES, REPORTS_DIR
from src.api.main import app
from src.data.loader import load_all_raw_datasets, load_raw_csv, validate_uploaded_geo_csv
from src.features.engineering import build_crash_lag_features
from src.geospatial.spatial_clustering import run_dbscan_haversine, validate_coordinates
from src.reports.report_generator import generate_pdf_summary_bytes
from src.utils import load_json


def test_raw_datasets_load_and_preserve_expected_shapes():
    raw = load_all_raw_datasets()
    assert set(raw.keys()) == {"road_crashes", "cases_and_fines", "traffic_offences", "drink_and_drive"}
    assert len(raw["road_crashes"]) == 19
    assert len(raw["cases_and_fines"]) == 15
    assert len(raw["traffic_offences"]) == 41  # 40 offences + reported Total row
    assert len(raw["drink_and_drive"]) == 13   # 12 months + reported Total row


def test_missing_file_raises_filenotfound():
    with pytest.raises(FileNotFoundError):
        load_raw_csv(RAW_FILES["road_crashes"].parent / "does_not_exist.csv")


def test_crashes_cleaning_and_arithmetic_consistency():
    df = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    assert len(df) == 19
    assert df["year"].min() == 2007 and df["year"].max() == 2025
    assert (df["fatal_accidents"] + df["non_fatal_accidents"] == df["total_accidents"]).all()
    assert (df["persons_killed"] >= df["fatal_accidents"]).all()
    assert df["total_accidents"].isna().sum() == 0
    assert df.duplicated().sum() == 0


def test_cases_fines_missing_ktc_not_silently_zeroed():
    df = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    assert len(df) == 15
    # 2011, 2012, 2019, 2020 were blank in source CSV and must stay NaN (ktc_reported == False)
    missing_yrs = df.loc[~df["ktc_reported"], "year"].tolist()
    assert missing_yrs == [2011, 2012, 2019, 2020]
    assert df.loc[~df["ktc_reported"], "ktc_act_cases"].isna().all()


def test_offences_tidy_preserves_missing_cells():
    off_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    assert len(off_long) == 40 * 8
    assert off_long["is_missing"].sum() > 0
    # 2023 has 13 unreported offence categories
    assert off_long[(off_long["year"] == 2023) & off_long["is_missing"]].shape[0] == 13


def test_drink_drive_date_parsing_and_partial_2018():
    dd = pd.read_csv(PROCESSED_FILES["drink_drive_monthly_clean"])
    assert len(dd) == 36
    parsed = pd.to_datetime(dd["date"], errors="raise")
    assert parsed.min().year == 2016 and parsed.max().year == 2018
    obs_2018 = dd[(dd["year"] == 2018) & (~dd["is_missing"])]
    assert len(obs_2018) == 2
    assert set(obs_2018["month"].tolist()) == {"January", "February"}


def test_temporal_integration_table_and_reconciliation():
    int_11_25 = pd.read_csv(PROCESSED_FILES["integrated_annual"])
    int_18_25 = pd.read_csv(PROCESSED_FILES["integrated_2018_2025"])
    assert len(int_11_25) == 15
    assert len(int_18_25) == 8
    assert "cases_per_recorded_crash" in int_11_25.columns
    assert int_11_25["year"].is_monotonic_increasing


def test_feature_engineering_no_future_leakage():
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    feat = build_crash_lag_features(crashes)
    # Row 0 must have NaN lag1, row 1 must equal row 0's actual total
    assert pd.isna(feat.loc[0, "lag1_total_accidents"])
    assert feat.loc[1, "lag1_total_accidents"] == feat.loc[0, "total_accidents"]


def test_coordinate_validation_and_dbscan_unit_fixture():
    # Pure unit-test fixture (NOT Bengaluru crash data, never displayed in dashboard!)
    fixture = pd.DataFrame({
        "latitude": [12.9716, 12.9718, 12.9720, 12.9717, 12.9719, 13.0350, 13.0352, 13.0351, 13.0353, 13.0354, 0.0, 99.0, 15.0],
        "longitude": [77.5946, 77.5947, 77.5945, 77.5948, 77.5944, 77.5970, 77.5972, 77.5971, 77.5973, 77.5974, 0.0, 77.5, 77.5],
    })
    cleaned, val = validate_coordinates(fixture)
    assert val["dropped_zero_island"] == 1
    assert val["dropped_invalid_range"] == 1
    assert val["dropped_outside_bengaluru_bbox"] == 1
    assert len(cleaned) == 10

    clustered, summary, meta = run_dbscan_haversine(fixture, eps_km=0.5, min_samples=4)
    assert meta["status"] == "ok"
    assert meta["n_clusters"] == 2
    assert len(summary) == 2


def test_uploaded_geo_csv_validation():
    bad_df = pd.DataFrame({"city": ["Bengaluru"], "count": [10]})
    assert validate_uploaded_geo_csv(bad_df)["valid"] is False
    empty_df = pd.DataFrame()
    assert validate_uploaded_geo_csv(empty_df)["valid"] is False
    ok_df = pd.DataFrame({"lat": [12.97], "lon": [77.59]})
    res = validate_uploaded_geo_csv(ok_df)
    assert res["valid"] is True and res["lat_col"] == "lat" and res["lon_col"] == "lon"


def test_ml_artifacts_trained_and_predict_cleanly():
    report = load_json(MODELS_DIR / "ml_evaluation_report.json")
    assert "model_a_severity_classification" in report
    assert "model_c_segmentation" in report
    assert "model_d_anomaly_detection" in report
    assert "model_e_forecasting" in report

    clf_path = MODELS_DIR / "model_a_severity_classifier.joblib"
    assert clf_path.exists()
    pipe = joblib.load(clf_path)

    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    feat_df = build_crash_lag_features(crashes).dropna(subset=["lag2_fatality_share_pct"])
    cols = report["model_a_severity_classification"]["features"]
    preds = pipe.predict(feat_df[cols].iloc[:3])
    assert set(np.unique(preds)).issubset({0, 1})


def test_csv_and_pdf_exports_non_empty():
    pdf_bytes = generate_pdf_summary_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
    assert (REPORTS_DIR / "eda_summary.json").exists()


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert client.get("/crashes?start_year=2020").status_code == 200
    assert client.get("/violations?year=2025").json()["count"] == 1
    assert client.get("/offences?category=Parking%20Violations").status_code == 200
    assert client.get("/models/metrics").status_code == 200
    assert client.get("/anomalies").status_code == 200
    assert client.get("/forecast").status_code == 200


def test_dashboard_module_imports():
    import app as dashboard_app  # noqa: F401
    from dashboard import views  # noqa: F401
    assert hasattr(views, "render_executive_overview")
    assert hasattr(views, "render_geospatial_intelligence")
