"""Six interactive page renderers for the Bengaluru Road Safety & Traffic Intelligence dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from config import FIGURES_DIR, PROCESSED_FILES, THEME
from dashboard.ui import apply_plotly_theme, render_hero, render_kpi
from src.data.loader import validate_uploaded_geo_csv
from src.geospatial.spatial_clustering import (
    build_bengaluru_context_map,
    build_hotspot_map,
    run_dbscan_haversine,
)
from src.reports.report_generator import generate_pdf_summary_bytes
from src.utils import format_indian_number


def render_executive_overview(data: dict) -> None:
    render_hero(
        "Smart-City Analytics • Actual BTP Aggregates",
        "Bengaluru Road Safety & Traffic Intelligence",
        "Executive synthesis of 19 years of recorded road crashes (2007–2025), 15 years of traffic enforcement & fines (2011–2025), 40 offence categories (2018–2025), and monthly Drink & Drive data (2016–2018).",
    )

    rc = data["eda"]["road_crashes"]
    en = data["eda"]["enforcement_cases_fines"]
    off = data["eda"]["traffic_offences"]
    latest = rc["latest_year"]

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Total Crashes (2007–25)", f"{rc['cumulative_total_accidents']:,}", f"{latest['year']}: {latest['total']:,} recorded", "navy")
    with c2:
        render_kpi("Persons Killed (2007–25)", f"{rc['cumulative_persons_killed']:,}", f"{latest['year']}: {latest['killed']:,} ({latest['fatality_share_pct']:.1f}% fatal share)", "danger")
    with c3:
        render_kpi("Cases Booked (2011–25)", format_indian_number(en["cumulative_cases_booked"]), f"Peak {en['peak_cases_year']['year']}: {format_indian_number(en['peak_cases_year']['value'])}", "")
    with c4:
        render_kpi("Fines Collected (2011–25)", f"₹{en['cumulative_fines_crores_inr']:,.1f} Cr", f"2025: ₹{en['peak_fines_year']['crores_inr']:,.1f} Cr (2.5× avg fine)", "teal")
    with c5:
        render_kpi("Automation Share (2025)", f"{en['automation_shift']['year_2025_share_pct']:.1f}%", f"Up from {en['automation_shift']['year_2011_share_pct']:.1f}% in 2011 (peak {en['automation_shift']['peak_share_pct']:.1f}%)", "amber")

    st.markdown(
        '<div class="callout-warn"><strong>Transparency Note on Granularity:</strong> All four supplied files are <b>city-level annual/monthly aggregates</b> (no incident coordinates, police stations, wards, or sub-daily timestamps). No fake crash locations or synthetic records are generated anywhere in this system. Raw counts are recorded totals, not exposure-normalized risk rates.</div>',
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns([1.35, 1])
    with col_l:
        crashes = data["crashes"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=crashes["year"], y=crashes["non_fatal_accidents"], name="Non-Fatal", marker_color="#93C5FD"))
        fig.add_trace(go.Bar(x=crashes["year"], y=crashes["fatal_accidents"], name="Fatal", marker_color=THEME["danger"]))
        fig.add_trace(go.Scatter(x=crashes["year"], y=crashes["fatality_share_pct"], name="Fatality Share (%)", yaxis="y2", mode="lines+markers", line=dict(color=THEME["primary"], width=2.5)))
        fig.update_layout(
            barmode="stack",
            title="Annual Road Crashes & Fatality Share (2007–2025)",
            yaxis=dict(title="Recorded Crashes"),
            yaxis2=dict(title="Fatality Share (%)", overlaying="y", side="right", showgrid=False),
            xaxis=dict(dtick=2),
        )
        st.plotly_chart(apply_plotly_theme(fig, 385), use_container_width=True)

    with col_r:
        top8 = pd.DataFrame(off["top10_offences"]).head(8).sort_values("cases", ascending=True)
        fig2 = px.bar(
            top8, x=top8["cases"] / 1e6, y="offence_type", orientation="h",
            title="Top 8 Traffic Offences (2018–2025, Millions)",
            labels={"x": "Cumulative Cases (M)", "offence_type": ""},
            color="share_pct", color_continuous_scale="Blues",
        )
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_plotly_theme(fig2, 385), use_container_width=True)

    col_m1, col_m2 = st.columns([1.2, 1])
    with col_m1:
        cf = data["cases_fines"]
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=cf["year"], y=cf["automation_case_share_pct"], name="Automation (ITMS/Camera) %", fill="tozeroy", line=dict(color=THEME["accent"], width=2.5)))
        fig3.add_trace(go.Scatter(x=cf["year"], y=cf["mv_act_case_share_pct"], name="Manual M.V. Act %", line=dict(color=THEME["primary"], width=2, dash="dash")))
        fig3.update_layout(title="Enforcement Regime Shift: Automation vs. Manual Share (%)", yaxis_title="Share of Cases (%)", xaxis=dict(dtick=2))
        st.plotly_chart(apply_plotly_theme(fig3, 330), use_container_width=True)

    with col_m2:
        st.markdown('<div class="section-title">Bengaluru Geographic Reference</div>', unsafe_allow_html=True)
        st_folium(build_bengaluru_context_map(), height=285, use_container_width=True, returned_objects=[])

    st.markdown('<div class="section-title">Headline Data-Driven Takeaways</div>', unsafe_allow_html=True)
    for finding in data["eda"]["key_findings"][:5]:
        st.markdown(f'<div class="finding-item">{finding}</div>', unsafe_allow_html=True)


def render_accident_analytics(data: dict) -> None:
    render_hero(
        "Phase 3 • Road Crash Intelligence",
        "Road Crash Trends & Severity Analysis",
        "Deep-dive into recorded fatal vs. non-fatal crashes, persons killed, lethality ratios, COVID-19 disruption, and YoY dynamics (2007–2025).",
    )

    crashes = data["crashes"].copy()
    yr_min, yr_max = int(crashes["year"].min()), int(crashes["year"].max())
    f1, f2 = st.columns([2, 1])
    with f1:
        selected_range = st.slider("Select Year Range", yr_min, yr_max, (yr_min, yr_max))
    with f2:
        exclude_covid = st.checkbox("Exclude COVID-19 Years (2020–2021)", value=False)

    filt = crashes[crashes["year"].between(selected_range[0], selected_range[1])]
    if exclude_covid:
        filt = filt[~filt["is_covid_year"]]

    if filt.empty:
        st.warning("No crash records match the selected filters. Adjust the year range.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Total Crashes (Filtered)", f"{int(filt['total_accidents'].sum()):,}", f"Avg {filt['total_accidents'].mean():,.0f} / year", "navy")
    with k2:
        render_kpi("Fatal Crashes", f"{int(filt['fatal_accidents'].sum()):,}", f"Peak: {int(filt['fatal_accidents'].max()):,} ({int(filt.loc[filt['fatal_accidents'].idxmax(), 'year'])})", "danger")
    with k3:
        render_kpi("Mean Fatality Share", f"{filt['fatality_share_pct'].mean():.1f}%", f"Range: {filt['fatality_share_pct'].min():.1f}%–{filt['fatality_share_pct'].max():.1f}%", "amber")
    with k4:
        render_kpi("Killed / Fatal Crash", f"{(filt['persons_killed'].sum() / filt['fatal_accidents'].sum()):.3f}", "Multi-fatality severity index", "teal")

    tab1, tab2, tab3 = st.tabs(["Trends & Fatalities", "Severity Ratios & Periods", "Data Quality & Table"])
    with tab1:
        c_l, c_r = st.columns(2)
        with c_l:
            fig = px.line(
                filt, x="year", y=["total_accidents", "non_fatal_accidents", "fatal_accidents", "persons_killed"],
                markers=True, title="Annual Crash & Fatality Trajectories",
                labels={"value": "Count", "variable": "Metric", "year": "Year"},
                color_discrete_sequence=[THEME["primary"], THEME["accent"], THEME["danger"], THEME["warning"]],
            )
            st.plotly_chart(apply_plotly_theme(fig, 380), use_container_width=True)
        with c_r:
            yoy_df = filt.dropna(subset=["yoy_total_pct"]).copy()
            yoy_df["dir"] = np.where(yoy_df["yoy_total_pct"] >= 0, "Increase", "Decrease")
            fig_y = px.bar(
                yoy_df, x="year", y="yoy_total_pct", color="dir",
                title="Year-over-Year % Change in Total Crashes",
                color_discrete_map={"Increase": THEME["danger"], "Decrease": THEME["accent_alt"]},
                labels={"yoy_total_pct": "YoY Change (%)", "year": "Year"},
            )
            fig_y.add_hline(y=0, line_color="#0F172A", line_width=1)
            st.plotly_chart(apply_plotly_theme(fig_y, 380), use_container_width=True)

    with tab2:
        c_l, c_r = st.columns(2)
        with c_l:
            fig_b = px.box(
                filt, x="period", y="fatality_share_pct", points="all", color="period",
                title="Fatality Share (%) Distribution by Period",
                labels={"fatality_share_pct": "Fatal / Total Crashes (%)", "period": ""},
            )
            fig_b.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig_b, 380), use_container_width=True)
        with c_r:
            fig_s = px.scatter(
                filt, x="total_accidents", y="fatal_accidents", size="persons_killed",
                color="fatality_share_pct", text="year", color_continuous_scale="Reds",
                title="Total vs. Fatal Crashes (Bubble = Persons Killed)",
                labels={"total_accidents": "Total Crashes", "fatal_accidents": "Fatal Crashes"},
            )
            fig_s.update_traces(textposition="top center", textfont_size=9)
            st.plotly_chart(apply_plotly_theme(fig_s, 380), use_container_width=True)

        st.markdown(
            '<div class="callout-box"><b>Analytical Observation:</b> While total crashes fell steeply from 8,426 (2007) to 4,893 (2025), fatal crashes fell far more modestly (957 to 843). Consequently, the share of fatal crashes shows a statistically significant upward monotonic trend (Spearman ρ = 0.81, p &lt; 0.0001).</div>',
            unsafe_allow_html=True,
        )

    with tab3:
        st.info("Location-wise, day-wise, hour-of-day, and vehicle-type crash breakdowns are unavailable in this city-level summary CSV. All arithmetic sums (`fatal + non_fatal == total`) passed with **0 mismatches**.")
        st.dataframe(filt[["year", "fatal_accidents", "persons_killed", "non_fatal_accidents", "total_accidents", "fatality_share_pct", "killed_per_fatal_crash", "yoy_total_pct", "period"]], use_container_width=True)


def render_violation_analytics(data: dict) -> None:
    render_hero(
        "Phase 3 & 5 • Enforcement & Offence Analytics",
        "Traffic Violations, Fines & Offence Segmentation",
        "Explore 15 years of cases/fines by Act, 40 offence categories (2018–2025), K-Means offence clusters, monthly Drink & Drive seasonality, and unusual spikes.",
    )

    cf = data["cases_fines"]
    off_long = data["offences_long"]
    clusters = data["offence_clusters"]
    dd = data["dd_monthly"]

    t1, t2, t3, t4 = st.tabs(["Cases & Fines by Act", "40 Offences Explorer", "Offence Clusters (K-Means)", "Drink & Drive Seasonality"])

    with t1:
        c_l, c_r = st.columns(2)
        with c_l:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cf["year"], y=cf["automation_cases"] / 1e6, stackgroup="one", name="Automation (ITMS)", line=dict(color=THEME["accent"])))
            fig.add_trace(go.Scatter(x=cf["year"], y=cf["mv_act_cases"] / 1e6, stackgroup="one", name="M.V. Act (Manual/Other)", line=dict(color=THEME["primary"])))
            fig.add_trace(go.Scatter(x=cf["year"], y=cf["towing_cases"] / 1e6, stackgroup="one", name="Towing", line=dict(color=THEME["warning"])))
            fig.update_layout(title="Cases Booked by Enforcement Channel (Millions)", yaxis_title="Cases (Millions)")
            st.plotly_chart(apply_plotly_theme(fig, 380), use_container_width=True)
        with c_r:
            fig_f = go.Figure()
            fig_f.add_trace(go.Bar(x=cf["year"], y=cf["total_fine_crores_inr"], name="Total Fines (INR Cr)", marker_color=THEME["accent_alt"]))
            fig_f.add_trace(go.Scatter(x=cf["year"], y=cf["avg_fine_per_case_inr"], name="Avg Fine/Case (INR)", yaxis="y2", mode="lines+markers", line=dict(color=THEME["danger"], width=2.5)))
            fig_f.update_layout(
                title="Total Fines Collected & Average Fine per Case",
                yaxis=dict(title="Total Fines (INR Cr)"),
                yaxis2=dict(title="Avg Fine/Case (INR)", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(apply_plotly_theme(fig_f, 380), use_container_width=True)

        st.dataframe(data["regimes"], use_container_width=True)

    with t2:
        f_col1, f_col2 = st.columns([1.2, 1.8])
        cats = ["All"] + sorted(off_long["offence_category"].unique().tolist())
        sel_cat = f_col1.selectbox("Filter by Safety Category", cats)
        off_opts = sorted(off_long["offence_type"].unique().tolist())
        if sel_cat != "All":
            off_opts = sorted(off_long[off_long["offence_category"] == sel_cat]["offence_type"].unique().tolist())
        sel_off = f_col2.multiselect("Highlight Specific Offences", off_opts, default=off_opts[:4])

        sub_long = off_long if sel_cat == "All" else off_long[off_long["offence_category"] == sel_cat]
        cat_yr = sub_long.groupby(["year", "offence_category"], as_index=False)["cases"].sum()
        fig_c = px.bar(cat_yr, x="year", y=cat_yr["cases"] / 1e6, color="offence_category", title="Annual Recorded Cases by Thematic Category (Millions)")
        fig_c.update_layout(yaxis_title="Cases (Millions)")
        st.plotly_chart(apply_plotly_theme(fig_c, 360), use_container_width=True)

        if sel_off:
            tr_df = off_long[off_long["offence_type"].isin(sel_off)]
            fig_t = px.line(tr_df, x="year", y="cases", color="offence_type", markers=True, title="Selected Offence Trends (2018–2025; gaps = unreported)")
            st.plotly_chart(apply_plotly_theme(fig_t, 350), use_container_width=True)

        st.warning("Blank cells in 2023 (13 offences) and 2025 (13 offences) are preserved as `NaN`, **not** replaced with 0, to distinguish unreported manual categories from true zero enforcement.")

    with t3:
        mc = data["ml"]["model_c_segmentation"]["offence_segmentation"]
        st.markdown(f"**K-Means Optimal Clustering:** `k = {mc['chosen_k']}` | Silhouette Score = **`{mc['chosen_silhouette']:.3f}`** | PCA Variance Explained = **`{sum(mc['pca_explained_variance_ratio'])*100:.1f}%`**")
        fig_cl = px.scatter(
            clusters, x="pca_1", y="pca_2", color="cluster_label",
            size="log10_total_cases", hover_name="offence_type",
            hover_data={"total_cases_2018_2025": ":,.0f", "overall_share_pct": ":.2f", "norm_trend_slope": ":.3f"},
            title="Behavioral Segmentation of 40 Bengaluru Traffic Offences (PCA 2D)",
            labels={"pca_1": f"PC1 ({mc['pca_explained_variance_ratio'][0]*100:.1f}%)", "pca_2": f"PC2 ({mc['pca_explained_variance_ratio'][1]*100:.1f}%)"},
        )
        st.plotly_chart(apply_plotly_theme(fig_cl, 410), use_container_width=True)
        st.dataframe(pd.DataFrame(mc["clusters"])[["cluster_label", "offence_count", "share_of_all_cases_pct", "avg_cv_volatility", "avg_norm_trend_slope", "avg_years_reported", "example_offences"]], use_container_width=True)

    with t4:
        dd_obs = dd[~dd["is_missing"]].copy()
        month_order = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        dd_obs["month"] = pd.Categorical(dd_obs["month"], categories=month_order, ordered=True)
        dd_obs = dd_obs.sort_values(["year", "month"])
        fig_dd = px.line(dd_obs, x="month", y="cases", color=dd_obs["year"].astype(str), markers=True, title="Monthly Drink & Drive Cases Booked (2016–2018; 2018 Jan–Feb only)")
        st.plotly_chart(apply_plotly_theme(fig_dd, 380), use_container_width=True)
        st.markdown('<div class="callout-box"><b>Data Quality Check:</b> In the raw 2016 Drink & Drive table, summing Jan–Dec yields <b>58,928</b> cases vs. the reported Total row of <b>59,028</b> (+100 discrepancy documented transparently in the data quality report).</div>', unsafe_allow_html=True)


def render_geospatial_intelligence(data: dict) -> None:
    render_hero(
        "Phase 4 • Geospatial Engine & Data Readiness",
        "Geospatial Intelligence & DBSCAN Hotspot Lab",
        "Honest Bengaluru city-level geographic reference plus an interactive Haversine DBSCAN clustering engine ready for any geocoded Bengaluru CSV.",
    )

    st.markdown(
        '<div class="callout-warn"><strong>Why aren\'t crash hotspot pins shown for the supplied CSVs?</strong> None of the four downloaded datasets contain latitude/longitude coordinates, police stations, wards, or intersection names. Following strict scientific integrity, <b>no synthetic coordinates were invented</b>. Raw counts cannot be mapped to fake locations or called exposure-normalized accident risk.</div>',
        unsafe_allow_html=True,
    )

    tab_ref, tab_lab = st.tabs(["Bengaluru City Reference Map", "Interactive Geocoded CSV Uploader (DBSCAN)"])
    with tab_ref:
        c1, c2 = st.columns([1.6, 1])
        with c1:
            st_folium(build_bengaluru_context_map(), height=440, use_container_width=True, returned_objects=[])
        with c2:
            st.markdown('<div class="section-title">Spatial Readiness Checklist</div>', unsafe_allow_html=True)
            st.markdown("""
            - ✅ **Haversine DBSCAN engine** implemented & tested (`src/geospatial/spatial_clustering.py`)
            - ✅ **Bengaluru Bounding Box validator** (`12.75–13.20° N`, `77.40–77.80° E`)
            - ✅ **Auto-eps k-distance elbow estimator** (90th percentile heuristic)
            - ✅ **Folium Density HeatMap & Layer Control**
            - ⚠️ **Supplied Dataset B & C coordinates:** *Not present in raw CSVs*
            - ⚠️ **Traffic exposure denominator (VKT / registered vehicles):** *Not present*
            """)
            st.markdown("**Risk vs. Count Distinction:** Even with geocoded data, raw crash counts reflect *recorded frequency*, not *actual accident risk*, until normalized by traffic volume, road length, or vehicle-km traveled.")

    with tab_lab:
        st.write("Upload any genuine geocoded CSV containing `latitude` and `longitude` (or `lat`/`lon`) columns to run live Haversine DBSCAN hotspot clustering:")
        uploaded = st.file_uploader("Upload Geocoded Incident CSV", type=["csv"], help="Max 250,000 rows. Processed in-memory only; never stored.")
        p1, p2, p3 = st.columns(3)
        auto_eps = p1.checkbox("Auto-estimate eps (km)", value=True)
        eps_km = p2.slider("DBSCAN eps (km)", 0.1, 5.0, 0.75, 0.05, disabled=auto_eps)
        min_samples = p3.slider("DBSCAN min_samples", 3, 50, 8, 1)

        if uploaded is not None:
            try:
                user_df = pd.read_csv(uploaded)
                check = validate_uploaded_geo_csv(user_df)
                if not check["valid"]:
                    st.error(check["error"])
                else:
                    with st.spinner("Validating coordinates and running Haversine DBSCAN..."):
                        clustered, summary_df, meta = run_dbscan_haversine(
                            user_df,
                            lat_col=check["lat_col"],
                            lon_col=check["lon_col"],
                            eps_km=None if auto_eps else eps_km,
                            min_samples=min_samples,
                        )
                    if meta["status"] != "ok":
                        st.warning("No valid coordinates fell inside the Bengaluru bounding box.")
                    else:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Valid Points", f"{meta['validation']['rows_valid']:,}")
                        m2.metric("Hotspot Clusters", f"{meta['n_clusters']}")
                        m3.metric("eps (km)", f"{meta['eps_km']:.3f}")
                        m4.metric("Noise Share", f"{meta['noise_share_pct']:.1f}%")
                        st_folium(build_hotspot_map(clustered, summary_df, check["lat_col"], check["lon_col"]), height=440, use_container_width=True, returned_objects=[])
                        st.dataframe(summary_df, use_container_width=True)
            except Exception as exc:
                st.error(f"Failed to process uploaded CSV: {exc}")
        else:
            st.info("No CSV uploaded yet. Upload a geocoded dataset to visualize density heatmaps and DBSCAN clusters.")


def render_machine_learning(data: dict) -> None:
    render_hero(
        "Phase 5 • Predictive & Unsupervised ML",
        "Machine Learning Evaluation & Forecasting",
        "Transparent, reproducible benchmarks across classification (Model A), clustering (Model C), anomaly detection (Model D), and walk-forward forecasting (Model E).",
    )

    ml = data["ml"]
    tab_a, tab_d, tab_e = st.tabs(["Model A: Severity-Share Classification", "Model D: Anomaly Detection", "Model E: Walk-Forward Forecasting"])

    with tab_a:
        ma = ml["model_a_severity_classification"]
        st.markdown(f'<div class="callout-warn"><b>Scope Adaptation:</b> {ma["task_note"]}<br/><b>Small-Sample Caveat:</b> {ma["small_sample_warning"]}</div>', unsafe_allow_html=True)

        rows = []
        for name, m in ma["models"].items():
            rows.append({
                "Model": name,
                "Accuracy": m["accuracy"],
                "Macro F1": m["macro_f1"],
                "Precision (Macro)": m["precision_macro"],
                "Recall (Macro)": m["recall_macro"],
                "Recall Class 0": m["recall_class_0"],
                "Recall Class 1": m["recall_class_1"],
                "ROC-AUC": m["roc_auc"],
            })
        comp_df = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
        st.dataframe(comp_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            best_name = ma["best_model"]
            cm = np.array(ma["models"][best_name]["confusion_matrix"])
            fig_cm = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                x=["Pred: Decrease/Flat", "Pred: Increase"],
                y=["Actual: Decrease/Flat", "Actual: Increase"],
                title=f"Confusion Matrix — {best_name} (LOOCV, N={ma['n_samples']})",
            )
            st.plotly_chart(apply_plotly_theme(fig_cm, 350), use_container_width=True)
        with c2:
            imp_df = pd.DataFrame(list(ma["best_model_feature_importance"].items()), columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)
            fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title=f"Feature Importance (|Coef|) — {best_name}", color="Importance", color_continuous_scale="Teal")
            fig_imp.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig_imp, 350), use_container_width=True)

    with tab_d:
        md = ml["model_d_anomaly_detection"]
        st.markdown(f'<div class="callout-box"><b>Interpretation Guardrail:</b> {md["disclaimer"]}</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        a1.metric("Annual Years Flagged", f"{md['annual_anomalies_flagged']}", str(md["annual_flagged_years"]))
        a2.metric("Offence-Year Shifts Flagged", f"{md['offence_yoy_anomalies_flagged']}", f"of {md['offence_yoy_evaluated_rows']} YoY rows")
        a3.metric("D&D Months Flagged", f"{md['drink_drive_months_flagged']}", "MAD |z| ≥ 2.0")

        scores = data["annual_scores"]
        fig_an = px.bar(
            scores, x="year", y="anomaly_score", color="iforest_anomaly",
            color_discrete_map={True: THEME["danger"], False: "#94A3B8"},
            title="Annual Isolation Forest Anomaly Scores (2011–2025)",
            labels={"anomaly_score": "Anomaly Score (higher = more unusual)", "iforest_anomaly": "Flagged"},
        )
        st.plotly_chart(apply_plotly_theme(fig_an, 340), use_container_width=True)
        st.dataframe(data["anomalies"], use_container_width=True)

    with tab_e:
        me = ml["model_e_forecasting"]
        st.markdown(f'<div class="callout-warn">{me["note"]}</div>', unsafe_allow_html=True)
        series_choice = st.selectbox("Select Forecast Target", ["total_accidents", "fatal_accidents", "persons_killed", "total_cases_booked"])
        info = me[series_choice]

        m_rows = [
            {"Model": k, "MAE": v["mae"], "RMSE": v["rmse"], "MAPE (%)": v["mape_pct"]}
            for k, v in info["models"].items()
        ]
        st.markdown(f"**Best Model (Walk-Forward Test {info['walk_forward_test_years']}):** `{info['best_model']}`")
        st.dataframe(pd.DataFrame(m_rows).sort_values("MAE"), use_container_width=True)

        fc_df = data["forecast"]
        if series_choice in ("total_accidents", "fatal_accidents", "persons_killed"):
            hist = fc_df[fc_df["series"] == "actual"]
            proj = fc_df[fc_df["series"] == "forecast"]
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=hist["year"], y=hist[series_choice], name="Actual", mode="lines+markers", line=dict(color=THEME["primary"], width=2.5)))
            fig_fc.add_trace(go.Scatter(x=proj["year"], y=proj[series_choice], name=f"Forecast ({info['best_model']})", mode="lines+markers", line=dict(color=THEME["accent"], width=2.5, dash="dash")))
            if series_choice == "total_accidents":
                fig_fc.add_trace(go.Scatter(
                    x=list(proj["year"]) + list(proj["year"])[::-1],
                    y=list(proj["upper_95"]) + list(proj["lower_95"])[::-1],
                    fill="toself", fillcolor="rgba(14,165,233,0.16)", line=dict(color="rgba(0,0,0,0)"),
                    name="Approx. 95% Interval",
                ))
            fig_fc.update_layout(title=f"Historical & 3-Year Forecast: {series_choice.replace('_', ' ').title()}", yaxis_title="Count")
            st.plotly_chart(apply_plotly_theme(fig_fc, 390), use_container_width=True)

        st.dataframe(pd.DataFrame(info["forecast_3yr"]), use_container_width=True)


def render_insights_and_reports(data: dict) -> None:
    render_hero(
        "Phase 6 & 11 • Findings, Audit & Exports",
        "Insights, Data Quality Audit & Downloadable Reports",
        "Verified non-causal findings, cross-dataset reconciliation checks, methodology limitations, and instant CSV/PDF exports.",
    )

    st.markdown('<div class="section-title">Key Verified Findings</div>', unsafe_allow_html=True)
    for i, f in enumerate(data["eda"]["key_findings"], 1):
        st.markdown(f'<div class="finding-item"><b>{i}.</b> {f}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Exploratory Spearman Correlation (Non-Causal, 2011–2025)</div>', unsafe_allow_html=True)
    corr_df = pd.DataFrame(data["eda"]["combined_correlations_spearman"])
    fig_corr = px.imshow(corr_df, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Spearman Correlation Matrix — Crashes & Enforcement (2011–2025)")
    st.plotly_chart(apply_plotly_theme(fig_corr, 460), use_container_width=True)
    st.caption(data["integration"]["causal_disclaimer"])

    st.markdown('<div class="section-title">Data Quality & Cross-Table Reconciliation</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**MV Act Table vs. Offences Table Total (2018–2025)**")
        st.dataframe(pd.DataFrame(data["integration"]["reconciliation_mv_vs_offences_2018_2025"]), use_container_width=True)
    with c2:
        st.markdown("**Documented Raw File Mapping (Filename Audit)**")
        inv_rows = [
            {"Logical Table": v["logical_name"], "Original Raw File": v["raw_filename"], "Rows": v["rows"], "Missing Cells": v["missing_cells_total"]}
            for v in data["quality"]["raw_inventory"].values()
        ]
        st.dataframe(pd.DataFrame(inv_rows), use_container_width=True)

    st.markdown('<div class="section-title">Downloadable Reports & Cleaned Datasets</div>', unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    pdf_bytes = generate_pdf_summary_bytes(data["eda"], data["ml"])
    d1.download_button("📄 Executive Report (PDF)", data=pdf_bytes, file_name="bengaluru_road_safety_executive_report.pdf", mime="application/pdf", use_container_width=True)
    d2.download_button("⬇ Crashes Clean (CSV)", data=data["crashes"].to_csv(index=False), file_name="crashes_annual_clean.csv", mime="text/csv", use_container_width=True)
    d3.download_button("⬇ Integrated 2011–25 (CSV)", data=data["integrated"].to_csv(index=False), file_name="integrated_annual_2011_2025.csv", mime="text/csv", use_container_width=True)
    d4.download_button("⬇ Offences Tidy (CSV)", data=data["offences_long"].to_csv(index=False), file_name="offences_long_clean.csv", mime="text/csv", use_container_width=True)

    st.markdown('<div class="section-title">Known Limitations & Future Improvements</div>', unsafe_allow_html=True)
    for lim in data["quality"]["global_limitations"]:
        st.markdown(f"- {lim}")
