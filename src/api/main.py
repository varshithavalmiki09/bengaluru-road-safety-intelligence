"""Optional FastAPI service exposing cleaned Bengaluru analytics, ML metrics, and forecasts."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, HTTPException

from config import MODELS_DIR, PROCESSED_FILES, REPORTS_DIR
from src.utils import load_json

app = FastAPI(
    title="Bengaluru Road Safety & Traffic Intelligence API",
    description="REST API serving validated Bengaluru road crash, enforcement, offence clustering, anomaly detection, and forecasting outputs.",
    version="1.0.0",
)


def _df_records(path) -> list[dict[str, Any]]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Processed artifact not found: {path.name}")
    df = pd.read_csv(path)
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Service liveness and artifact readiness check."""
    return {
        "status": "ok",
        "artifacts": {
            "crashes_clean": PROCESSED_FILES["crashes_clean"].exists(),
            "cases_fines_clean": PROCESSED_FILES["cases_fines_clean"].exists(),
            "offences_long_clean": PROCESSED_FILES["offences_long_clean"].exists(),
            "eda_summary": (REPORTS_DIR / "eda_summary.json").exists(),
            "ml_evaluation": (MODELS_DIR / "ml_evaluation_report.json").exists(),
        },
    }


@app.get("/summary")
def get_summary() -> Dict[str, Any]:
    """Return quantitative EDA summary."""
    p = REPORTS_DIR / "eda_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="EDA summary not generated yet.")
    return load_json(p)


@app.get("/crashes")
def get_crashes(start_year: int | None = None, end_year: int | None = None):
    """Return cleaned annual road crashes (2007–2025) with optional year filter."""
    rows = _df_records(PROCESSED_FILES["crashes_clean"])
    if start_year is not None:
        rows = [r for r in rows if r["year"] >= start_year]
    if end_year is not None:
        rows = [r for r in rows if r["year"] <= end_year]
    return {"count": len(rows), "data": rows}


@app.get("/violations")
def get_violations(year: int | None = None):
    """Return cleaned annual enforcement cases & fines (2011–2025)."""
    rows = _df_records(PROCESSED_FILES["cases_fines_clean"])
    if year is not None:
        rows = [r for r in rows if r["year"] == year]
    return {"count": len(rows), "data": rows}


@app.get("/offences")
def get_offences(year: int | None = None, category: str | None = None):
    """Return cleaned tidy traffic offences breakdown (2018–2025)."""
    rows = _df_records(PROCESSED_FILES["offences_long_clean"])
    if year is not None:
        rows = [r for r in rows if r["year"] == year]
    if category is not None:
        rows = [r for r in rows if r["offence_category"].lower() == category.lower()]
    return {"count": len(rows), "data": rows}


@app.get("/models/metrics")
def get_model_metrics() -> Dict[str, Any]:
    """Return consolidated ML evaluation metrics across Models A–E."""
    p = MODELS_DIR / "ml_evaluation_report.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="ML evaluation report not generated yet.")
    return load_json(p)


@app.get("/anomalies")
def get_anomalies():
    """Return detected statistical & Isolation Forest anomalies."""
    rows = _df_records(MODELS_DIR / "detected_anomalies.csv")
    return {"count": len(rows), "data": rows}


@app.get("/forecast")
def get_forecast():
    """Return actual and 3-year projected crash totals."""
    rows = _df_records(MODELS_DIR / "crash_forecast_results.csv")
    return {"count": len(rows), "data": rows}
