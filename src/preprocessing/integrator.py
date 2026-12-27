"""Temporal integration module across Bengaluru crash and traffic enforcement tables."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from config import PROCESSED_FILES
from src.utils import get_logger, save_json

logger = get_logger(__name__)


def build_integrated_datasets() -> Dict[str, Any]:
    """Integrate cleaned tables strictly on exact shared dimension: calendar 'year'."""
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    cases_fines = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    offences_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    dd_annual = pd.read_csv(PROCESSED_FILES["drink_drive_annual_clean"])

    # Aggregate offence table to annual summary + thematic category totals
    off_total = (
        offences_long.groupby("year", as_index=False)
        .agg(
            offence_table_total_cases=("cases", "sum"),
            offence_categories_reported=("is_missing", lambda s: int((~s).sum())),
            offence_categories_missing=("is_missing", lambda s: int(s.sum())),
        )
    )
    off_cat_pivot = (
        offences_long.pivot_table(
            index="year",
            columns="offence_category",
            values="cases",
            aggfunc=lambda s: s.sum(min_count=1),
        )
        .reset_index()
    )
    off_cat_pivot.columns = [
        "year" if c == "year" else "cat_" + c.lower().replace(" & ", "_").replace(" ", "_")
        for c in off_cat_pivot.columns
    ]

    # Key safety-critical individual offences pivoted for comparative analysis
    focus_offences = {
        "Rider- without Helmet": "off_rider_no_helmet",
        "Pillion Rider- without Helmet": "off_pillion_no_helmet",
        "Without Safety belt": "off_no_seatbelt",
        "Over speeding": "off_overspeeding",
        "Drunken driving": "off_drunken_driving",
        "Jumping traffic signal": "off_signal_jump",
        "Wrong parking": "off_wrong_parking",
        "Using Mobile phone": "off_mobile_phone",
        "Triple riding": "off_triple_riding",
        "Reckless driving": "off_reckless_driving",
    }
    focus_pivot = (
        offences_long[offences_long["offence_type"].isin(focus_offences.keys())]
        .pivot(index="year", columns="offence_type", values="cases")
        .rename(columns=focus_offences)
        .reset_index()
    )

    # Full 2011–2025 integration (inner join on exact year between crashes & cases/fines)
    integrated_11_25 = crashes.merge(
        cases_fines, on="year", how="inner", suffixes=("_crash", "_enf")
    )
    # Harmonize shared flag
    if "is_covid_year_crash" in integrated_11_25.columns:
        integrated_11_25["is_covid_year"] = integrated_11_25["is_covid_year_crash"]
        integrated_11_25 = integrated_11_25.drop(columns=["is_covid_year_crash", "is_covid_year_enf"])

    integrated_11_25 = integrated_11_25.merge(off_total, on="year", how="left")
    integrated_11_25 = integrated_11_25.merge(
        dd_annual[["year", "months_reported", "drink_drive_cases_monthly_sum", "is_complete_year"]],
        on="year",
        how="left",
    )

    # Cross-table reconciliation (cases_and_fines vs offences summary total, 2018–2025)
    integrated_11_25["enf_vs_offence_table_diff"] = (
        integrated_11_25["total_cases_booked"] - integrated_11_25["offence_table_total_cases"]
    )
    integrated_11_25["cases_per_recorded_crash"] = (
        integrated_11_25["total_cases_booked"] / integrated_11_25["total_accidents"]
    )
    integrated_11_25["fine_inr_per_recorded_crash"] = (
        integrated_11_25["total_fine_collected_inr"] / integrated_11_25["total_accidents"]
    )
    integrated_11_25["enf_vs_offence_pct_gap"] = (
        integrated_11_25["enf_vs_offence_table_diff"] / integrated_11_25["total_cases_booked"]
    ) * 100.0

    # 2018–2025 enriched table with offence category & key offence breakdown
    integrated_18_25 = (
        integrated_11_25[integrated_11_25["year"] >= 2018]
        .merge(off_cat_pivot, on="year", how="left")
        .merge(focus_pivot, on="year", how="left")
        .sort_values("year")
        .reset_index(drop=True)
    )

    # Cross-check Drunken driving overlap between monthly D&D and offences table (2018 only)
    dd_2018_note = "Only Jan–Feb 2018 exist in monthly Drink & Drive (12,277 cases) vs full-year 2018 Drunken driving (53,092 cases); partial-year vs full-year."

    integrated_11_25.to_csv(PROCESSED_FILES["integrated_annual"], index=False)
    integrated_18_25.to_csv(PROCESSED_FILES["integrated_2018_2025"], index=False)

    reconciliation_rows = []
    for _, r in integrated_18_25.iterrows():
        reconciliation_rows.append({
            "year": int(r["year"]),
            "mv_act_table_total": float(r["total_cases_booked"]),
            "offences_table_total": float(r["offence_table_total_cases"]),
            "diff_cases": float(r["enf_vs_offence_table_diff"]),
            "pct_gap": float(round(r["enf_vs_offence_pct_gap"], 3)),
        })

    # Compute exact correlation summary (strictly labeled associative, non-causal)
    corr_pairs = [
        ("total_cases_booked", "total_accidents"),
        ("automation_case_share_pct", "total_accidents"),
        ("automation_case_share_pct", "fatality_share_pct"),
        ("avg_fine_per_case_inr", "total_accidents"),
        ("avg_fine_per_case_inr", "persons_killed"),
    ]
    correlations = {}
    for x, y in corr_pairs:
        sub = integrated_11_25[[x, y]].dropna()
        correlations[f"{x}__vs__{y}"] = {
            "n_years": int(len(sub)),
            "pearson_r": float(sub[x].corr(sub[y], method="pearson")),
            "spearman_rho": float(sub[x].corr(sub[y], method="spearman")),
        }

    report = {
        "join_key": "year (exact calendar year, integer)",
        "matching_confidence": "100% deterministic exact key match on integer calendar year.",
        "join_dimensions_unavailable": [
            "geographic_area / ward",
            "police_station",
            "traffic_zone",
            "latitude / longitude coordinates",
            "date (month/day) across all datasets",
            "hour_of_day / day_of_week",
        ],
        "table_coverage": {
            "road_crashes": "2007–2025 (19 years)",
            "cases_and_fines": "2011–2025 (15 years)",
            "traffic_offences": "2018–2025 (8 years, 40 categories)",
            "drink_and_drive_monthly": "2016–2018 (26 valid months; 2018 partial Jan–Feb)",
            "integrated_annual_2011_2025": f"{len(integrated_11_25)} rows",
            "integrated_annual_2018_2025": f"{len(integrated_18_25)} rows",
        },
        "reconciliation_mv_vs_offences_2018_2025": reconciliation_rows,
        "drink_drive_2018_note": dd_2018_note,
        "exploratory_correlations_non_causal": correlations,
        "causal_disclaimer": "Correlations between annual enforcement totals/fines and annual crash totals reflect concurrent trends, reporting changes, automation rollout, and COVID-19 disruption — they MUST NOT be interpreted as causal effects.",
    }
    save_json(report, PROCESSED_FILES["integration_summary"])
    logger.info("Integration complete: 2011–2025 (%d rows), 2018–2025 (%d rows)", len(integrated_11_25), len(integrated_18_25))
    return report


if __name__ == "__main__":
    build_integrated_datasets()
