"""Shared smart-city UI styling, KPI cards, and cached data loaders for Streamlit."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from config import MODELS_DIR, PROCESSED_FILES, REPORTS_DIR, THEME
from src.utils import load_json

CUSTOM_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}
    .main .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {THEME['primary']} 0%, #172554 100%);
        color: #E2E8F0;
    }}
    section[data-testid="stSidebar"] * {{
        color: #E2E8F0 !important;
    }}
    section[data-testid="stSidebar"] .stRadio label {{
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.48rem 0.7rem;
        margin-bottom: 0.25rem;
        transition: all 0.15s ease;
    }}
    section[data-testid="stSidebar"] .stRadio label:hover {{
        background: rgba(14,165,233,0.22);
        border-color: rgba(14,165,233,0.55);
    }}
    .hero-banner {{
        background: linear-gradient(125deg, #0F172A 0%, #1E293B 58%, #0369A1 100%);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        color: #FFFFFF;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(14, 165, 233, 0.25);
    }}
    .hero-title {{
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
    }}
    .hero-subtitle {{
        font-size: 0.93rem;
        color: #CBD5E1;
        margin: 0.35rem 0 0 0;
    }}
    .hero-badge {{
        display: inline-block;
        background: rgba(14, 165, 233, 0.22);
        color: #7DD3FC;
        border: 1px solid rgba(125, 211, 252, 0.4);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }}
    .kpi-card {{
        background: #FFFFFF;
        border-radius: 14px;
        padding: 1.0rem 1.15rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        border-top: 4px solid {THEME['accent']};
        height: 100%;
    }}
    .kpi-card.danger {{ border-top-color: {THEME['danger']}; }}
    .kpi-card.teal {{ border-top-color: {THEME['accent_alt']}; }}
    .kpi-card.amber {{ border-top-color: {THEME['warning']}; }}
    .kpi-card.navy {{ border-top-color: {THEME['primary']}; }}
    .kpi-label {{
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .kpi-value {{
        font-size: 1.62rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.2rem 0;
        line-height: 1.15;
    }}
    .kpi-delta {{
        font-size: 0.79rem;
        color: #475569;
    }}
    .callout-box {{
        background: #F0F9FF;
        border-left: 4px solid #0EA5E9;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        font-size: 0.89rem;
        color: #0F172A;
        margin: 0.7rem 0;
    }}
    .callout-warn {{
        background: #FFFBEB;
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        font-size: 0.88rem;
        color: #78350F;
        margin: 0.7rem 0;
    }}
    .section-title {{
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.3rem;
        margin: 1.1rem 0 0.75rem 0;
    }}
    .finding-item {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #14B8A6;
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
        color: #1E293B;
    }}
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str = "", variant: str = "") -> None:
    cls = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig, height: int = 390):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=14, color="#0F172A"),
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC",
    )
    return fig


@st.cache_data(show_spinner=False)
def load_all_artifacts() -> Dict[str, Any]:
    """Load all processed CSVs and evaluation JSONs cleanly with Streamlit caching."""
    data = {
        "crashes": pd.read_csv(PROCESSED_FILES["crashes_clean"]),
        "cases_fines": pd.read_csv(PROCESSED_FILES["cases_fines_clean"]),
        "offences_long": pd.read_csv(PROCESSED_FILES["offences_long_clean"]),
        "offences_wide": pd.read_csv(PROCESSED_FILES["offences_wide_clean"]),
        "dd_monthly": pd.read_csv(PROCESSED_FILES["drink_drive_monthly_clean"]),
        "integrated": pd.read_csv(PROCESSED_FILES["integrated_annual"]),
        "offence_clusters": pd.read_csv(PROCESSED_FILES["offence_profiles"].parent / "offence_clusters.csv"),
        "regimes": pd.read_csv(PROCESSED_FILES["cases_fines_clean"].parent / "enforcement_regimes.csv"),
        "anomalies": pd.read_csv(MODELS_DIR / "detected_anomalies.csv"),
        "annual_scores": pd.read_csv(MODELS_DIR / "annual_anomaly_scores.csv"),
        "forecast": pd.read_csv(MODELS_DIR / "crash_forecast_results.csv"),
        "eda": load_json(REPORTS_DIR / "eda_summary.json"),
        "quality": load_json(PROCESSED_FILES["data_quality_summary"]),
        "integration": load_json(PROCESSED_FILES["integration_summary"]),
        "ml": load_json(MODELS_DIR / "ml_evaluation_report.json"),
    }
    return data
