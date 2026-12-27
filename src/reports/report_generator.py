"""Exportable CSV & PDF executive report builder using fpdf2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from config import EXPORTS_DIR, MODELS_DIR, REPORTS_DIR
from src.utils import load_json


def _safe_ascii(text: str) -> str:
    """Replace Unicode typography chars unsupported by core Helvetica PDF font."""
    return (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("₹", "INR ")
        .replace("•", "*")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("×", "x")
        .replace("°", " deg ")
        .replace("→", "->")
    )


def generate_pdf_summary_bytes(
    eda: Dict[str, Any] | None = None,
    ml: Dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean multi-section PDF executive report from actual computed metrics."""
    if eda is None:
        eda = load_json(REPORTS_DIR / "eda_summary.json")
    if ml is None:
        ml = load_json(MODELS_DIR / "ml_evaluation_report.json")

    pdf = FPDF()
    pdf.set_margins(14, 14, 14)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(14, 9)
    pdf.cell(pdf.epw, 8, "Bengaluru Road Safety & Traffic Intelligence Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(14, 19)
    pdf.cell(pdf.epw, 6, "Data Science Portfolio Project | Actual City-Level Aggregate Records (2007-2025)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(15, 23, 42)
    pdf.set_xy(14, 39)

    rc = eda["road_crashes"]
    en = eda["enforcement_cases_fines"]
    off = eda["traffic_offences"]

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 7, "1. Executive Metrics Snapshot", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    metrics_lines = [
        f"Road Crashes Coverage: {rc['years_covered']} | Cumulative Total: {rc['cumulative_total_accidents']:,} | Killed: {rc['cumulative_persons_killed']:,}",
        f"Latest Crash Year ({rc['latest_year']['year']}): {rc['latest_year']['total']:,} total | {rc['latest_year']['fatal']:,} fatal ({rc['latest_year']['fatality_share_pct']:.1f}% share) | {rc['latest_year']['killed']:,} killed",
        f"Traffic Enforcement Coverage: {en['years_covered']} | Cumulative Cases: {en['cumulative_cases_booked']/1e7:.2f} Cr | Cumulative Fines: INR {en['cumulative_fines_crores_inr']:,.2f} Cr",
        f"Automation Shift: {en['automation_shift']['year_2011_share_pct']:.1f}% (2011) -> {en['automation_shift']['peak_share_pct']:.1f}% ({en['automation_shift']['peak_share_year']}) -> {en['automation_shift']['year_2025_share_pct']:.1f}% (2025)",
        f"Offence Breakdown (2018-2025): {off['distinct_offence_types']} types | Top 5 share = {off['top5_concentration_pct']:.1f}%",
    ]
    for line in metrics_lines:
        pdf.set_x(14)
        pdf.multi_cell(pdf.epw, 5.4, _safe_ascii("- " + line))

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(14)
    pdf.cell(pdf.epw, 7, "2. Key Data-Driven Findings", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.2)
    for idx, finding in enumerate(eda["key_findings"], 1):
        pdf.set_x(14)
        pdf.multi_cell(pdf.epw, 5.1, _safe_ascii(f"{idx}. {finding}"))

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(14)
    pdf.cell(pdf.epw, 7, "3. Machine Learning Evaluation Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.2)
    ma = ml["model_a_severity_classification"]
    bm = ma["best_model"]
    bm_res = ma["models"][bm]
    pdf.set_x(14)
    pdf.multi_cell(
        pdf.epw, 5.1,
        _safe_ascii(f"Model A (Annual Fatality-Share Direction, LOOCV N={ma['n_samples']}): Best={bm} | Accuracy={bm_res['accuracy']:.3f} | Macro-F1={bm_res['macro_f1']:.3f}"),
    )
    mc = ml["model_c_segmentation"]["offence_segmentation"]
    pdf.set_x(14)
    pdf.multi_cell(
        pdf.epw, 5.1,
        _safe_ascii(f"Model C (Offence Clustering, K-Means N={mc['n_offences']}): k={mc['chosen_k']} | Silhouette={mc['chosen_silhouette']:.3f}"),
    )
    md = ml["model_d_anomaly_detection"]
    pdf.set_x(14)
    pdf.multi_cell(
        pdf.epw, 5.1,
        _safe_ascii(f"Model D (Anomaly Detection): {md['annual_anomalies_flagged']} annual years flagged {md['annual_flagged_years']}; {md['offence_yoy_anomalies_flagged']} offence-year shifts flagged; {md['drink_drive_months_flagged']} D&D months flagged."),
    )
    me_t = ml["model_e_forecasting"]["total_accidents"]
    me_f = me_t["models"][me_t["best_model"]]
    pdf.set_x(14)
    pdf.multi_cell(
        pdf.epw, 5.1,
        _safe_ascii(f"Model E (Total Crashes Forecast, Walk-Forward Test {me_t['walk_forward_test_years']}): Best={me_t['best_model']} | MAE={me_f['mae']:.1f} | RMSE={me_f['rmse']:.1f} | MAPE={me_f['mape_pct']:.1f}%"),
    )

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(14)
    pdf.cell(pdf.epw, 7, "4. Methodology Caveats & Data Limitations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.0)
    caveats = [
        "All four supplied files are city-level aggregated summaries, not individual crash or citation records.",
        "No latitude/longitude coordinates, police stations, wards, or sub-daily timestamps are present; no coordinates were invented.",
        "Traffic exposure denominators (vehicle registrations, VKT, population) are absent; raw counts are NOT exposure-normalized risk.",
        "Correlations between enforcement/fines and crash counts are non-causal and confounded by ITMS automation rollout and COVID-19.",
        "Statistical anomalies indicate unusual shifts in reported/enforcement figures, not confirmed illegal activity.",
    ]
    for c in caveats:
        pdf.set_x(14)
        pdf.multi_cell(pdf.epw, 4.9, _safe_ascii("- " + c))

    return bytes(pdf.output())


def save_pdf_report() -> Path:
    """Persist executive PDF report into reports/exports/."""
    pdf_bytes = generate_pdf_summary_bytes()
    out_path = EXPORTS_DIR / "bengaluru_road_safety_executive_report.pdf"
    out_path.write_bytes(pdf_bytes)
    return out_path


if __name__ == "__main__":
    p = save_pdf_report()
    print(f"Saved PDF report -> {p}")
