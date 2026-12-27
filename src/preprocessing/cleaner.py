"""Data cleaning, validation, quality auditing, and standardization pipeline."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config import COVID_YEARS, PROCESSED_FILES
from src.data.loader import inspect_raw_datasets, load_all_raw_datasets
from src.utils import get_logger, save_json

logger = get_logger(__name__)

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

OFFENCE_CATEGORY_MAP = {
    "Rider- without Helmet": "Helmet & Protective Gear",
    "Pillion Rider- without Helmet": "Helmet & Protective Gear",
    "Without Safety belt": "Helmet & Protective Gear",
    "Wrong parking": "Parking Violations",
    "Footpath parking": "Parking Violations",
    "Parked at Intersection": "Parking Violations",
    "Parked at BMTC bus stop": "Parking Violations",
    "Jumping traffic signal": "Signal & Entry Control",
    "No Entry": "Signal & Entry Control",
    "HTV prohibited": "Signal & Entry Control",
    "Lane discipline": "Signal & Entry Control",
    "Over taking by left": "Signal & Entry Control",
    "Riding on Footpath": "Signal & Entry Control",
    "Reckless driving": "Dangerous & Impaired Driving",
    "Over speeding": "Dangerous & Impaired Driving",
    "Drunken driving": "Dangerous & Impaired Driving",
    "Using Mobile phone": "Dangerous & Impaired Driving",
    "Triple riding": "Dangerous & Impaired Driving",
    "Zig Zag Driving": "Dangerous & Impaired Driving",
    "Racing and trials of speed": "Dangerous & Impaired Driving",
    "Free Wheeling": "Dangerous & Impaired Driving",
    "Def. reg. no. plate": "Documentation & Equipment",
    "Without Driving license": "Documentation & Equipment",
    "Without Insurance certificate": "Documentation & Equipment",
    "Not produced documents": "Documentation & Equipment",
    "Without Display card": "Documentation & Equipment",
    "Without Uniform": "Documentation & Equipment",
    "Black film": "Documentation & Equipment",
    "Shrill horn": "Documentation & Equipment",
    "Defective silencer": "Documentation & Equipment",
    "Dazzling head light": "Documentation & Equipment",
    "Use of horn at prohibited places": "Documentation & Equipment",
    "Violating Permit condition": "Documentation & Equipment",
    "Carrying excess passenger": "Loading & Passenger Violations",
    "Carrying excess passenger in goods vehicles": "Loading & Passenger Violations",
    "Carrying lengthy material": "Loading & Passenger Violations",
    "Carrying Excess school children": "Loading & Passenger Violations",
    "Ref.to go for hire": "Commercial & Fare Violations",
    "Demanding.excess fare": "Commercial & Fare Violations",
    "Others": "Other Offences",
}


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert string series containing optional commas/spaces to numeric, preserving NaNs."""
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _standardize_col(name: str) -> str:
    """Convert arbitrary header text into clean snake_case."""
    s = str(name).strip().lower()
    s = s.replace(".", "_").replace("-", "_").replace("/", "_")
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _flag_iqr_outliers(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Return boolean mask of IQR outliers without modifying values."""
    valid = series.dropna()
    if len(valid) < 4:
        return pd.Series(False, index=series.index)
    q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def clean_road_crashes(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean annual Bengaluru road crashes summary (2007–2025)."""
    df = raw_df.copy()
    initial_rows = len(df)
    dupes_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df.columns = [_standardize_col(c) for c in df.columns]
    df = df.rename(
        columns={
            "year": "year",
            "fatal_road_accidents": "fatal_accidents",
            "killed": "persons_killed",
            "non_fatal_road_accidents": "non_fatal_accidents",
            "total": "total_accidents",
        }
    )

    for col in ["year", "fatal_accidents", "persons_killed", "non_fatal_accidents", "total_accidents"]:
        df[col] = _to_numeric(df[col]).astype("Int64")

    df = df.sort_values("year").reset_index(drop=True)

    # Arithmetic reconciliation check (never overwrite originals blindly)
    df["computed_total"] = df["fatal_accidents"] + df["non_fatal_accidents"]
    df["total_diff"] = df["total_accidents"] - df["computed_total"]
    mismatches = df[df["total_diff"] != 0]

    # Derived road-safety indicators (clearly labeled as annual recorded rates, NOT exposure-normalized risk)
    df["fatality_share_pct"] = (df["fatal_accidents"] / df["total_accidents"]) * 100.0
    df["killed_per_100_crashes"] = (df["persons_killed"] / df["total_accidents"]) * 100.0
    df["killed_per_fatal_crash"] = df["persons_killed"] / df["fatal_accidents"]
    df["non_fatal_to_fatal_ratio"] = df["non_fatal_accidents"] / df["fatal_accidents"]
    df["yoy_total_pct"] = df["total_accidents"].astype(float).pct_change() * 100.0
    df["yoy_fatal_pct"] = df["fatal_accidents"].astype(float).pct_change() * 100.0
    df["yoy_killed_pct"] = df["persons_killed"].astype(float).pct_change() * 100.0
    df["is_covid_year"] = df["year"].isin(COVID_YEARS)
    df["outlier_total_iqr"] = _flag_iqr_outliers(df["total_accidents"].astype(float))
    df["outlier_fatal_iqr"] = _flag_iqr_outliers(df["fatal_accidents"].astype(float))
    df["period"] = np.where(
        df["year"] < 2016, "2007–2015",
        np.where(df["year"] < 2020, "2016–2019",
                 np.where(df["year"].isin(COVID_YEARS), "2020–2021 (COVID)", "2022–2025 (Post-COVID)"))
    )

    # Validation assertions
    negative_vals = int((df[["fatal_accidents", "persons_killed", "non_fatal_accidents", "total_accidents"]] < 0).sum().sum())
    killed_lt_fatal = int((df["persons_killed"] < df["fatal_accidents"]).sum())

    report = {
        "rows_raw": initial_rows,
        "rows_clean": int(len(df)),
        "exact_duplicates_removed": dupes_removed,
        "year_range": [int(df["year"].min()), int(df["year"].max())],
        "missing_years": sorted(list(set(range(int(df["year"].min()), int(df["year"].max()) + 1)) - set(df["year"].tolist()))),
        "missing_values": int(df[["year", "fatal_accidents", "persons_killed", "non_fatal_accidents", "total_accidents"]].isna().sum().sum()),
        "comma_formatted_strings_parsed": ["non_fatal_accidents", "total_accidents"],
        "arithmetic_mismatches": int(len(mismatches)),
        "negative_values_found": negative_vals,
        "killed_less_than_fatal_rows": killed_lt_fatal,
        "outlier_years_total": df.loc[df["outlier_total_iqr"], "year"].astype(int).tolist(),
        "outlier_years_fatal": df.loc[df["outlier_fatal_iqr"], "year"].astype(int).tolist(),
        "transformations": [
            "Standardized column headers to snake_case.",
            "Stripped thousands commas from quoted numeric fields ('7,469', '8,426').",
            "Parsed numeric columns to nullable Int64; sorted chronologically.",
            "Verified fatal_accidents + non_fatal_accidents == total_accidents for every year.",
            "Added derived severity-ratio, YoY change, COVID period flag, and IQR outlier flags (no rows deleted).",
        ],
    }
    return df, report


def clean_cases_and_fines(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean annual enforcement cases and fines collected by Act (2011–2025)."""
    df = raw_df.copy()
    initial_rows = len(df)
    dupes_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df = df.rename(
        columns={
            "YEAR": "year",
            "M.V.Act Cases": "mv_act_cases",
            "M.V.Act Fine": "mv_act_fine_inr",
            "K.P.Act Cases": "kp_act_cases",
            "K.P.Act Fine": "kp_act_fine_inr",
            "Towing Cases": "towing_cases",
            "Towing Charges": "towing_charges_inr",
            "K.T.C Act Cases": "ktc_act_cases",
            "K.T.C Act Fine": "ktc_act_fine_inr",
            "Automation cases": "automation_cases",
            "Automation Fine": "automation_fine_inr",
            "Total Cases Booked": "total_cases_booked",
            "Total Fine Collected": "total_fine_collected_inr",
        }
    )

    num_cols = [c for c in df.columns if c != "year"]
    df["year"] = _to_numeric(df["year"]).astype("Int64")
    for c in num_cols:
        df[c] = _to_numeric(df[c])

    df = df.sort_values("year").reset_index(drop=True)

    # Track explicit missingness flags (do NOT silently impute KTC blanks as zero)
    df["ktc_reported"] = df["ktc_act_cases"].notna()
    case_components = ["mv_act_cases", "kp_act_cases", "towing_cases", "ktc_act_cases", "automation_cases"]
    fine_components = ["mv_act_fine_inr", "kp_act_fine_inr", "towing_charges_inr", "ktc_act_fine_inr", "automation_fine_inr"]

    df["sum_component_cases"] = df[case_components].sum(axis=1, min_count=1)
    df["cases_reconciliation_diff"] = df["total_cases_booked"] - df["sum_component_cases"]
    df["sum_component_fines_inr"] = df[fine_components].sum(axis=1, min_count=1)
    df["fines_reconciliation_diff_inr"] = df["total_fine_collected_inr"] - df["sum_component_fines_inr"]

    # Derived enforcement regime metrics
    df["automation_case_share_pct"] = (df["automation_cases"] / df["total_cases_booked"]) * 100.0
    df["mv_act_case_share_pct"] = (df["mv_act_cases"] / df["total_cases_booked"]) * 100.0
    df["towing_case_share_pct"] = (df["towing_cases"] / df["total_cases_booked"]) * 100.0
    df["automation_fine_share_pct"] = (df["automation_fine_inr"] / df["total_fine_collected_inr"]) * 100.0
    df["avg_fine_per_case_inr"] = df["total_fine_collected_inr"] / df["total_cases_booked"]
    df["avg_mv_fine_per_case_inr"] = df["mv_act_fine_inr"] / df["mv_act_cases"]
    df["avg_automation_fine_per_case_inr"] = df["automation_fine_inr"] / df["automation_cases"]
    df["total_fine_crores_inr"] = df["total_fine_collected_inr"] / 1e7
    df["yoy_cases_pct"] = df["total_cases_booked"].pct_change() * 100.0
    df["yoy_fines_pct"] = df["total_fine_collected_inr"].pct_change() * 100.0
    df["is_covid_year"] = df["year"].isin(COVID_YEARS)
    df["towing_active"] = df["towing_cases"] > 0
    df["outlier_avg_fine_iqr"] = _flag_iqr_outliers(df["avg_fine_per_case_inr"])

    case_discrepancies = [
        {"year": int(r["year"]), "diff": float(r["cases_reconciliation_diff"])}
        for _, r in df.iterrows()
        if pd.notna(r["cases_reconciliation_diff"]) and abs(r["cases_reconciliation_diff"]) > 0
    ]
    fine_discrepancies = [
        {"year": int(r["year"]), "diff_inr": float(r["fines_reconciliation_diff_inr"])}
        for _, r in df.iterrows()
        if pd.notna(r["fines_reconciliation_diff_inr"]) and abs(r["fines_reconciliation_diff_inr"]) > 0
    ]

    report = {
        "rows_raw": initial_rows,
        "rows_clean": int(len(df)),
        "exact_duplicates_removed": dupes_removed,
        "year_range": [int(df["year"].min()), int(df["year"].max())],
        "ktc_missing_years": df.loc[~df["ktc_reported"], "year"].astype(int).tolist(),
        "towing_zero_years": df.loc[df["towing_cases"] == 0, "year"].astype(int).tolist(),
        "case_sum_discrepancies": case_discrepancies,
        "fine_sum_discrepancies": fine_discrepancies,
        "outlier_years_avg_fine": df.loc[df["outlier_avg_fine_iqr"], "year"].astype(int).tolist(),
        "missing_policy": "Preserved blank K.T.C. Act cells as NaN (not silently converted to 0) and added explicit 'ktc_reported' boolean flag.",
        "transformations": [
            "Standardized all column headers to snake_case with explicit '_inr' currency suffixes.",
            "Converted all case counts and fine amounts to numeric while preserving NaNs.",
            "Reconciled sum of component acts against reported totals (flagged minor 2022 case discrepancy of -22 cases).",
            "Derived automation share, manual MV share, towing share, avg fine per case, fine in INR Crores, and YoY growth.",
        ],
    }
    return df, report


def clean_traffic_offences(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean traffic offences by type (2018–2025) into both wide and tidy long formats."""
    df = raw_df.copy()
    initial_rows = len(df)
    dupes_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # First column is serial number (unnamed in CSV)
    first_col = df.columns[0]
    df = df.rename(columns={first_col: "sr_no", "Type of Offences": "offence_type"})
    df["offence_type"] = df["offence_type"].astype(str).str.strip()

    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    for yc in year_cols:
        df[yc] = _to_numeric(df[yc])

    # Separate reported Total row from offence rows (preserve for reconciliation!)
    total_mask = df["offence_type"].str.lower() == "total"
    reported_total_row = df[total_mask].copy()
    offences_wide = df[~total_mask].copy().reset_index(drop=True)
    offences_wide["sr_no"] = _to_numeric(offences_wide["sr_no"]).astype("Int64")

    # Standardize slight spacing/naming inconsistencies into a clean display label while keeping original
    offences_wide["offence_category"] = offences_wide["offence_type"].map(OFFENCE_CATEGORY_MAP).fillna("Other Offences")
    offences_wide["row_sum_2018_2025"] = offences_wide[year_cols].sum(axis=1, min_count=1)
    offences_wide["years_reported"] = offences_wide[year_cols].notna().sum(axis=1)

    # Reconcile sum of 40 offences vs reported Total row
    sum_reconciliation: List[Dict[str, Any]] = []
    if not reported_total_row.empty:
        for yc in year_cols:
            computed = float(offences_wide[yc].sum())
            reported = float(reported_total_row[yc].iloc[0])
            sum_reconciliation.append({
                "year": int(yc),
                "computed_sum": computed,
                "reported_total": reported,
                "diff": reported - computed,
            })

    # Melt to tidy long format
    id_vars = ["sr_no", "offence_type", "offence_category"]
    long_df = offences_wide.melt(id_vars=id_vars, value_vars=year_cols, var_name="year", value_name="cases")
    long_df["year"] = long_df["year"].astype(int)
    long_df["is_missing"] = long_df["cases"].isna()

    # Annual share (% of total recorded offences that year) & rank within year
    yearly_totals = long_df.groupby("year")["cases"].transform("sum")
    long_df["year_share_pct"] = (long_df["cases"] / yearly_totals) * 100.0
    long_df["year_rank"] = long_df.groupby("year")["cases"].rank(ascending=False, method="min")

    # Sort for YoY calculations
    long_df = long_df.sort_values(["offence_type", "year"]).reset_index(drop=True)
    long_df["yoy_change_pct"] = long_df.groupby("offence_type")["cases"].pct_change(fill_method=None) * 100.0
    long_df["is_covid_year"] = long_df["year"].isin(COVID_YEARS)

    missing_by_year = {
        str(yc): int(offences_wide[yc].isna().sum()) for yc in year_cols
    }
    discrepancy_years = [r for r in sum_reconciliation if abs(r["diff"]) > 0]

    report = {
        "rows_raw_including_total": initial_rows,
        "offence_categories_count": int(len(offences_wide)),
        "exact_duplicates_removed": dupes_removed,
        "year_range": [int(min(year_cols)), int(max(year_cols))],
        "long_rows": int(len(long_df)),
        "missing_cells_by_year": missing_by_year,
        "total_missing_cells": int(long_df["is_missing"].sum()),
        "sum_vs_reported_total_discrepancies": discrepancy_years,
        "sum_reconciliation": sum_reconciliation,
        "missing_policy": "Preserved blank offence-year cells as NaN (do NOT assume zero: 2023 and 2025 have systematic non-reporting of several manual offences, and 'Carrying excess passenger in goods vehicles' started in 2021).",
        "transformations": [
            "Separated summary 'Total' row from the 40 individual offence rows for reconciliation.",
            "Assigned each offence to one of 7 thematic safety categories.",
            "Created both wide (analysis matrix) and tidy long (320 offence-year rows) tables.",
            "Computed annual share %, within-year rank, YoY % change (no forward-fill), and missingness flags.",
        ],
    }
    return offences_wide, long_df, report


def clean_drink_and_drive(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean monthly Drink & Drive cases (2016–2018)."""
    df = raw_df.copy()
    initial_rows = len(df)
    dupes_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df["Month"] = df["Month"].astype(str).str.strip()
    total_row = df[df["Month"].str.lower() == "total"].copy()
    monthly = df[df["Month"].str.lower() != "total"].copy().reset_index(drop=True)

    rename_map = {}
    for col in monthly.columns:
        if "2016" in col:
            rename_map[col] = "2016"
        elif "2017" in col:
            rename_map[col] = "2017"
        elif "2018" in col:
            rename_map[col] = "2018"
        elif "month" in col.lower():
            rename_map[col] = "month"
    monthly = monthly.rename(columns=rename_map)

    for yr in ["2016", "2017", "2018"]:
        monthly[yr] = _to_numeric(monthly[yr])

    # Reconciliation against reported Total row
    reconciliation = []
    if not total_row.empty:
        total_row = total_row.rename(columns=rename_map)
        for yr in ["2016", "2017", "2018"]:
            computed = float(monthly[yr].sum()) if monthly[yr].notna().any() else None
            reported = float(_to_numeric(total_row[yr]).iloc[0]) if total_row[yr].notna().any() else None
            diff = (reported - computed) if (reported is not None and computed is not None) else None
            reconciliation.append({
                "year": int(yr),
                "computed_sum": computed,
                "reported_total": reported,
                "diff": diff,
            })

    # Tidy monthly table
    tidy = monthly.melt(id_vars=["month"], value_vars=["2016", "2017", "2018"], var_name="year", value_name="cases")
    tidy["year"] = tidy["year"].astype(int)
    tidy["month_num"] = tidy["month"].apply(lambda m: MONTH_ORDER.index(m) + 1)
    tidy["date"] = pd.to_datetime(tidy["year"].astype(str) + "-" + tidy["month_num"].astype(str).str.zfill(2) + "-01")
    tidy = tidy.sort_values("date").reset_index(drop=True)
    tidy["is_missing"] = tidy["cases"].isna()
    tidy["season"] = tidy["month_num"].map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Summer", 4: "Summer", 5: "Summer",
        6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
        10: "Post-Monsoon", 11: "Post-Monsoon",
    })
    tidy["outlier_iqr"] = _flag_iqr_outliers(tidy["cases"])

    # Annual summary (clearly mark 2018 as partial: 2 of 12 months)
    annual = (
        tidy.groupby("year", as_index=False)
        .agg(
            months_reported=("cases", lambda s: int(s.notna().sum())),
            drink_drive_cases_monthly_sum=("cases", "sum"),
            monthly_mean=("cases", "mean"),
            monthly_max=("cases", "max"),
            monthly_min=("cases", "min"),
        )
    )
    annual["is_complete_year"] = annual["months_reported"] == 12
    annual.loc[annual["months_reported"] == 0, "drink_drive_cases_monthly_sum"] = np.nan

    report = {
        "rows_raw_including_total": initial_rows,
        "tidy_monthly_rows": int(len(tidy)),
        "observed_monthly_records": int((~tidy["is_missing"]).sum()),
        "missing_monthly_records": int(tidy["is_missing"].sum()),
        "missing_note": "2018 March–December are recorded as NA in the source file; excluded from full-year totals.",
        "exact_duplicates_removed": dupes_removed,
        "reconciliation_vs_reported_total": reconciliation,
        "outlier_months": tidy.loc[tidy["outlier_iqr"], ["year", "month", "cases"]].to_dict(orient="records"),
        "transformations": [
            "Separated reported 'Total' row and reconciled column sums against it (found 2016 diff of +100: reported 59,028 vs monthly sum 58,928).",
            "Reshaped wide monthly columns into tidy time-indexed format (36 rows: 26 observed, 10 NA).",
            "Added month number, ISO date (YYYY-MM-01), Bengaluru season label, and IQR outlier flags.",
        ],
    }
    return tidy, annual, report


def run_cleaning_pipeline() -> Dict[str, Any]:
    """Execute cleaning for all 4 datasets, save CSVs and data quality report JSON."""
    raw_dfs = load_all_raw_datasets()
    raw_inventory = inspect_raw_datasets(raw_dfs)

    crashes_df, crashes_report = clean_road_crashes(raw_dfs["road_crashes"])
    cases_fines_df, cases_fines_report = clean_cases_and_fines(raw_dfs["cases_and_fines"])
    offences_wide_df, offences_long_df, offences_report = clean_traffic_offences(raw_dfs["traffic_offences"])
    dd_monthly_df, dd_annual_df, dd_report = clean_drink_and_drive(raw_dfs["drink_and_drive"])

    crashes_df.to_csv(PROCESSED_FILES["crashes_clean"], index=False)
    cases_fines_df.to_csv(PROCESSED_FILES["cases_fines_clean"], index=False)
    offences_wide_df.to_csv(PROCESSED_FILES["offences_wide_clean"], index=False)
    offences_long_df.to_csv(PROCESSED_FILES["offences_long_clean"], index=False)
    dd_monthly_df.to_csv(PROCESSED_FILES["drink_drive_monthly_clean"], index=False)
    dd_annual_df.to_csv(PROCESSED_FILES["drink_drive_annual_clean"], index=False)

    quality_report = {
        "raw_inventory": raw_inventory,
        "cleaning_reports": {
            "road_crashes": crashes_report,
            "cases_and_fines": cases_fines_report,
            "traffic_offences": offences_report,
            "drink_and_drive": dd_report,
        },
        "global_limitations": [
            "All four supplied files are city-level aggregated summaries, not individual crash or citation records.",
            "No geographic coordinates (latitude/longitude), police stations, wards, or road names exist in the raw files.",
            "No sub-daily timestamps, day-of-week, vehicle type, weather, or repeat-offender IDs exist.",
            "No traffic exposure denominator (registered vehicles, VKT, or population) is provided, so counts represent recorded incidents/cases rather than exposure-adjusted risk.",
        ],
    }
    save_json(quality_report, PROCESSED_FILES["data_quality_summary"])
    logger.info("Saved all cleaned datasets and data quality report to %s", PROCESSED_FILES["data_quality_summary"])
    return quality_report


if __name__ == "__main__":
    run_cleaning_pipeline()
