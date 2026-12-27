"""Streamlit entry point for the Bengaluru Road Safety & Traffic Intelligence System."""

from __future__ import annotations

import streamlit as st

from dashboard.ui import inject_css, load_all_artifacts
from dashboard.views import (
    render_accident_analytics,
    render_executive_overview,
    render_geospatial_intelligence,
    render_insights_and_reports,
    render_machine_learning,
    render_violation_analytics,
)

st.set_page_config(
    page_title="Bengaluru Road Safety & Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

PAGES = {
    "📊 Executive Overview": render_executive_overview,
    "🚨 Accident Analytics": render_accident_analytics,
    "🚔 Traffic Violation Analytics": render_violation_analytics,
    "🗺️ Geospatial Intelligence": render_geospatial_intelligence,
    "🤖 Machine Learning": render_machine_learning,
    "📑 Insights & Reports": render_insights_and_reports,
}

with st.sidebar:
    st.markdown("### 🚦 Bengaluru Traffic AI")
    st.caption("Road Safety & Enforcement Intelligence System")
    st.markdown("---")
    selected_page = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        """
        **Data Coverage**
        - Crashes: `2007–2025` (19 yrs)
        - Cases & Fines: `2011–2025` (15 yrs)
        - Offences (40): `2018–2025` (8 yrs)
        - Drink & Drive: `2016–2018` (26 mos)

        **Integrity Policy**
        - Actual data only (zero fabrication)
        - Non-causal correlation framing
        - Explicit missingness preservation
        """
    )

try:
    with st.spinner("Loading validated datasets and model artifacts..."):
        artifacts = load_all_artifacts()
except FileNotFoundError as exc:
    st.error(
        f"Required processed artifact is missing: {exc}. "
        "Run the pipeline first: `python -m src.preprocessing.cleaner && python -m src.preprocessing.integrator && python -m src.analysis.eda && python -m src.models.train_all`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error loading dashboard artifacts: {exc}")
    st.stop()

PAGES[selected_page](artifacts)
