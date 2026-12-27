"""Comprehensive quantitative EDA across all cleaned Bengaluru datasets."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED_FILES, REPORTS_DIR
from src.utils import get_logger, save_json

logger = get_logger(__name__)


def run_eda_summary() -> Dict[str, Any]:
    """Compute exact, auditable statistical summaries and findings for every dataset."""
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    cf = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    off_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    off_wide = pd.read_csv(PROCESSED_FILES["offences_wide_clean"])
    dd_m = pd.read_csv(PROCESSED_FILES["drink_drive_monthly_clean"])
    int_11_25 = pd.read_csv(PROCESSED_FILES["integrated_annual"])

    # --- Road Crashes (2007–2025) ---
    peak_total = crashes.loc[crashes["total_accidents"].idxmax()]
    min_total = crashes.loc[crashes["total_accidents"].idxmin()]
    peak_fatal = crashes.loc[crashes["fatal_accidents"].idxmax()]
    min_fatal = crashes.loc[crashes["fatal_accidents"].idxmin()]
    peak_killed = crashes.loc[crashes["persons_killed"].idxmax()]
    latest_crash = crashes.loc[crashes["year"].idxmax()]
    earliest_crash = crashes.loc[crashes["year"].idxmin()]

    pre_covid = crashes[(crashes["year"] >= 2017) & (crashes["year"] <= 2019)]
    covid = crashes[crashes["year"].isin([2020, 2021])]
    post_covid = crashes[crashes["year"] >= 2022]

    crash_summary = {
        "years_covered": f"{int(crashes['year'].min())}–{int(crashes['year'].max())} ({len(crashes)} years)",
        "cumulative_total_accidents": int(crashes["total_accidents"].sum()),
        "cumulative_fatal_accidents": int(crashes["fatal_accidents"].sum()),
        "cumulative_non_fatal_accidents": int(crashes["non_fatal_accidents"].sum()),
        "cumulative_persons_killed": int(crashes["persons_killed"].sum()),
        "overall_fatality_share_pct": float(crashes["fatal_accidents"].sum() / crashes["total_accidents"].sum() * 100),
        "mean_annual_accidents": float(crashes["total_accidents"].mean()),
        "mean_annual_fatal": float(crashes["fatal_accidents"].mean()),
        "mean_annual_killed": float(crashes["persons_killed"].mean()),
        "peak_total_year": {"year": int(peak_total["year"]), "value": int(peak_total["total_accidents"])},
        "lowest_total_year": {"year": int(min_total["year"]), "value": int(min_total["total_accidents"])},
        "peak_fatal_year": {"year": int(peak_fatal["year"]), "value": int(peak_fatal["fatal_accidents"])},
        "lowest_fatal_year": {"year": int(min_fatal["year"]), "value": int(min_fatal["fatal_accidents"])},
        "peak_killed_year": {"year": int(peak_killed["year"]), "value": int(peak_killed["persons_killed"])},
        "latest_year": {
            "year": int(latest_crash["year"]),
            "total": int(latest_crash["total_accidents"]),
            "fatal": int(latest_crash["fatal_accidents"]),
            "non_fatal": int(latest_crash["non_fatal_accidents"]),
            "killed": int(latest_crash["persons_killed"]),
            "fatality_share_pct": float(latest_crash["fatality_share_pct"]),
        },
        "earliest_vs_latest_total_pct_change": float(
            (latest_crash["total_accidents"] - earliest_crash["total_accidents"]) / earliest_crash["total_accidents"] * 100
        ),
        "earliest_vs_latest_fatal_pct_change": float(
            (latest_crash["fatal_accidents"] - earliest_crash["fatal_accidents"]) / earliest_crash["fatal_accidents"] * 100
        ),
        "fatality_share_range_pct": [float(crashes["fatality_share_pct"].min()), float(crashes["fatality_share_pct"].max())],
        "period_means": {
            "pre_covid_2017_2019_total": float(pre_covid["total_accidents"].mean()),
            "pre_covid_2017_2019_fatal": float(pre_covid["fatal_accidents"].mean()),
            "covid_2020_2021_total": float(covid["total_accidents"].mean()),
            "covid_2020_2021_fatal": float(covid["fatal_accidents"].mean()),
            "post_covid_2022_2025_total": float(post_covid["total_accidents"].mean()),
            "post_covid_2022_2025_fatal": float(post_covid["fatal_accidents"].mean()),
        },
    }

    # Trend test (Spearman monotonic trend on fatality_share_pct)
    rho_fat_share, p_fat_share = stats.spearmanr(crashes["year"], crashes["fatality_share_pct"])
    rho_tot, p_tot = stats.spearmanr(crashes["year"], crashes["total_accidents"])
    crash_summary["monotonic_trend_tests"] = {
        "total_accidents_vs_year": {"spearman_rho": float(rho_tot), "p_value": float(p_tot)},
        "fatality_share_pct_vs_year": {"spearman_rho": float(rho_fat_share), "p_value": float(p_fat_share)},
    }

    # --- Cases & Fines (2011–2025) ---
    peak_cases = cf.loc[cf["total_cases_booked"].idxmax()]
    peak_fines = cf.loc[cf["total_fine_collected_inr"].idxmax()]
    peak_auto_share = cf.loc[cf["automation_case_share_pct"].idxmax()]
    first_cf = cf.iloc[0]
    last_cf = cf.iloc[-1]

    enforcement_summary = {
        "years_covered": f"{int(cf['year'].min())}–{int(cf['year'].max())} ({len(cf)} years)",
        "cumulative_cases_booked": float(cf["total_cases_booked"].sum()),
        "cumulative_fines_inr": float(cf["total_fine_collected_inr"].sum()),
        "cumulative_fines_crores_inr": float(cf["total_fine_collected_inr"].sum() / 1e7),
        "cumulative_automation_cases": float(cf["automation_cases"].sum()),
        "cumulative_mv_act_cases": float(cf["mv_act_cases"].sum()),
        "cumulative_towing_cases": float(cf["towing_cases"].sum()),
        "peak_cases_year": {"year": int(peak_cases["year"]), "value": float(peak_cases["total_cases_booked"])},
        "peak_fines_year": {
            "year": int(peak_fines["year"]),
            "inr": float(peak_fines["total_fine_collected_inr"]),
            "crores_inr": float(peak_fines["total_fine_crores_inr"]),
        },
        "automation_shift": {
            "year_2011_share_pct": float(first_cf["automation_case_share_pct"]),
            "peak_share_year": int(peak_auto_share["year"]),
            "peak_share_pct": float(peak_auto_share["automation_case_share_pct"]),
            "year_2025_share_pct": float(last_cf["automation_case_share_pct"]),
        },
        "avg_fine_per_case_2011_inr": float(first_cf["avg_fine_per_case_inr"]),
        "avg_fine_per_case_2025_inr": float(last_cf["avg_fine_per_case_inr"]),
        "avg_fine_multiple_2011_to_2025": float(last_cf["avg_fine_per_case_inr"] / first_cf["avg_fine_per_case_inr"]),
        "towing_zero_from_2023": bool((cf[cf["year"] >= 2023]["towing_cases"] == 0).all()),
    }

    # --- Offences Breakdown (2018–2025) ---
    top10_off = (
        off_long.groupby("offence_type", as_index=False)["cases"]
        .sum()
        .sort_values("cases", ascending=False)
        .head(10)
    )
    total_off_sum = float(off_long["cases"].sum())
    top10_off["share_pct"] = top10_off["cases"] / total_off_sum * 100.0

    cat_summary = (
        off_long.groupby("offence_category", as_index=False)["cases"]
        .sum()
        .sort_values("cases", ascending=False)
    )
    cat_summary["share_pct"] = cat_summary["cases"] / total_off_sum * 100.0

    # Top 5 share concentration
    top5_share = float(top10_off.head(5)["share_pct"].sum())
    offence_summary = {
        "years_covered": "2018–2025 (8 years)",
        "distinct_offence_types": int(len(off_wide)),
        "total_recorded_offence_cases": total_off_sum,
        "top5_concentration_pct": top5_share,
        "top10_offences": top10_off.to_dict(orient="records"),
        "by_category": cat_summary.to_dict(orient="records"),
        "missing_cells_2023": int(off_long[(off_long["year"] == 2023) & off_long["is_missing"]].shape[0]),
        "missing_cells_2025": int(off_long[(off_long["year"] == 2025) & off_long["is_missing"]].shape[0]),
    }

    # --- Drink & Drive Monthly (2016–2018) ---
    dd_obs = dd_m[~dd_m["is_missing"]].copy()
    dd_complete = dd_obs[dd_obs["year"].isin([2016, 2017])]
    month_avg = dd_complete.groupby("month", as_index=False)["cases"].mean().sort_values("cases", ascending=False)
    season_avg = dd_complete.groupby("season", as_index=False)["cases"].mean().sort_values("cases", ascending=False)
    dd_peak = dd_obs.loc[dd_obs["cases"].idxmax()]
    dd_low = dd_obs.loc[dd_obs["cases"].idxmin()]

    dd_summary = {
        "observed_months": int(len(dd_obs)),
        "total_observed_cases": float(dd_obs["cases"].sum()),
        "sum_2016": float(dd_obs[dd_obs["year"] == 2016]["cases"].sum()),
        "sum_2017": float(dd_obs[dd_obs["year"] == 2017]["cases"].sum()),
        "sum_2018_jan_feb_only": float(dd_obs[dd_obs["year"] == 2018]["cases"].sum()),
        "yoy_2016_to_2017_pct": float(
            (dd_obs[dd_obs["year"] == 2017]["cases"].sum() - dd_obs[dd_obs["year"] == 2016]["cases"].sum())
            / dd_obs[dd_obs["year"] == 2016]["cases"].sum() * 100
        ),
        "peak_month_observed": {"year": int(dd_peak["year"]), "month": dd_peak["month"], "cases": float(dd_peak["cases"])},
        "lowest_month_observed": {"year": int(dd_low["year"]), "month": dd_low["month"], "cases": float(dd_low["cases"])},
        "avg_by_month_2016_2017": month_avg.to_dict(orient="records"),
        "avg_by_season_2016_2017": season_avg.to_dict(orient="records"),
    }

    # --- Combined Enforcement vs Crash Associations (strictly non-causal) ---
    corr_matrix_cols = [
        "total_accidents", "fatal_accidents", "persons_killed", "fatality_share_pct",
        "total_cases_booked", "automation_case_share_pct", "mv_act_case_share_pct",
        "towing_cases", "total_fine_crores_inr", "avg_fine_per_case_inr",
    ]
    corr_pearson = int_11_25[corr_matrix_cols].corr(method="pearson").round(4).to_dict()
    corr_spearman = int_11_25[corr_matrix_cols].corr(method="spearman").round(4).to_dict()

    # Key data-driven takeaways
    key_findings = [
        f"Total recorded crashes fell from {int(earliest_crash['total_accidents']):,} (2007) to {int(latest_crash['total_accidents']):,} (2025), a {crash_summary['earliest_vs_latest_total_pct_change']:.1f}% reduction, largely driven by fewer non-fatal crashes.",
        f"Fatal crashes dropped less sharply ({int(earliest_crash['fatal_accidents']):,} in 2007 vs {int(latest_crash['fatal_accidents']):,} in 2025, {crash_summary['earliest_vs_latest_fatal_pct_change']:.1f}%), pushing fatality share from {earliest_crash['fatality_share_pct']:.1f}% (2007) to {latest_crash['fatality_share_pct']:.1f}% (2025) (Spearman rho = {rho_fat_share:.2f}, p = {p_fat_share:.4g}).",
        f"2020–2021 marked the lowest crash totals on record (3,236 and 3,213), reflecting COVID-19 mobility restrictions; post-COVID crashes rebounded to 4,974 (2023) and 4,893 (2025), with fatal crashes surging back to 882 in 2023.",
        f"Automated (camera/ITMS) enforcement transformed Bengaluru traffic policing: its share of total cases rose from {first_cf['automation_case_share_pct']:.1f}% (2011) to {peak_auto_share['automation_case_share_pct']:.1f}% ({int(peak_auto_share['year'])}) and {last_cf['automation_case_share_pct']:.1f}% (2025).",
        f"Average collected fine per booked case jumped {enforcement_summary['avg_fine_multiple_2011_to_2025']:.1f}x from INR {first_cf['avg_fine_per_case_inr']:.0f} (2011) to INR {last_cf['avg_fine_per_case_inr']:.0f} (2025), peaking at INR {last_cf['total_fine_crores_inr']:.2f} Cr in 2025.",
        f"Top 5 offences account for {top5_share:.1f}% of all {total_off_sum/1e7:.2f} Cr recorded offence cases (2018–2025), led by Rider without Helmet, Pillion without Helmet, Wrong Parking, Jumping Traffic Signal, and Without Safety Belt.",
        f"Towing cases dropped sharply after 2017 (2.70 lakh) and were reported as 0 in 2023–2025, while {offence_summary['missing_cells_2023']} offence categories had blank entries in 2023 and {offence_summary['missing_cells_2025']} in 2025.",
        f"Monthly Drink & Drive enforcement (2016–2017) peaked in December (avg {month_avg.iloc[0]['cases']:,.0f} cases; Dec 2017 hit 10,517) and dipped in May (avg {month_avg.iloc[-1]['cases']:,.0f} cases).",
    ]

    eda = {
        "road_crashes": crash_summary,
        "enforcement_cases_fines": enforcement_summary,
        "traffic_offences": offence_summary,
        "drink_and_drive_monthly": dd_summary,
        "combined_correlations_pearson": corr_pearson,
        "combined_correlations_spearman": corr_spearman,
        "key_findings": key_findings,
    }
    out_path = REPORTS_DIR / "eda_summary.json"
    save_json(eda, out_path)
    logger.info("Saved EDA summary -> %s", out_path)
    return eda


if __name__ == "__main__":
    run_eda_summary()
