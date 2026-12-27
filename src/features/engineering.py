"""Feature engineering for offence segmentation and leakage-free time-series modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import PROCESSED_FILES
from src.utils import get_logger

logger = get_logger(__name__)


def build_offence_profiles() -> pd.DataFrame:
    """Create one feature row per traffic offence (N=40) capturing 2018–2025 behavior."""
    off_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    off_wide = pd.read_csv(PROCESSED_FILES["offences_wide_clean"])
    year_cols = [str(y) for y in range(2018, 2026)]

    # Yearly totals for relative share computation
    yearly_tot = off_long.groupby("year")["cases"].sum().to_dict()

    records = []
    for _, row in off_wide.iterrows():
        off_name = row["offence_type"]
        cat = row["offence_category"]
        vals = {int(y): row[y] for y in year_cols}
        series = pd.Series(vals, dtype=float)
        valid = series.dropna()

        total_cases = float(valid.sum())
        mean_cases = float(valid.mean())
        std_cases = float(valid.std(ddof=0)) if len(valid) > 1 else 0.0
        cv_volatility = (std_cases / mean_cases) if mean_cases > 0 else 0.0

        # Early (2018-2019) vs Recent (2024-2025) share comparison
        shares = pd.Series({y: (v / yearly_tot[y] * 100.0) if pd.notna(v) else np.nan for y, v in vals.items()})
        early_mean = series.loc[[2018, 2019]].mean()
        covid_mean = series.loc[[2020, 2021]].mean()
        recent_mean = series.loc[[2024, 2025]].mean()

        # Ratios safely capped/handled when denominators are missing or zero
        log_total = float(np.log10(max(total_cases, 1.0)))
        recent_vs_early_ratio = (
            float(recent_mean / early_mean)
            if pd.notna(recent_mean) and pd.notna(early_mean) and early_mean > 0
            else np.nan
        )
        covid_vs_early_ratio = (
            float(covid_mean / early_mean)
            if pd.notna(covid_mean) and pd.notna(early_mean) and early_mean > 0
            else np.nan
        )
        # 2023 reporting drop indicator (missing or massive drop relative to 2022)
        val_2022 = series.loc[2022]
        val_2023 = series.loc[2023]
        missing_in_2023 = bool(pd.isna(val_2023))
        missing_in_2025 = bool(pd.isna(series.loc[2025]))
        retention_2023_vs_2022 = (
            0.0 if missing_in_2023
            else (float(val_2023 / val_2022) if pd.notna(val_2022) and val_2022 > 0 else np.nan)
        )

        # Normalized linear trend slope across valid years (standardized to mean)
        if len(valid) >= 3 and mean_cases > 0:
            x = valid.index.values.astype(float)
            y_norm = valid.values / mean_cases
            slope = float(np.polyfit(x, y_norm, 1)[0])
        else:
            slope = 0.0

        # Peak year
        peak_year = int(valid.idxmax())
        min_year = int(valid.idxmin())

        # Overall 2018-2025 share
        overall_share_pct = float(total_cases / sum(yearly_tot.values()) * 100.0)

        records.append({
            "offence_type": off_name,
            "offence_category": cat,
            "total_cases_2018_2025": total_cases,
            "log10_total_cases": log_total,
            "overall_share_pct": overall_share_pct,
            "mean_annual_cases": mean_cases,
            "mean_share_pct": float(shares.mean()),
            "years_reported": int(valid.count()),
            "missing_in_2023": missing_in_2023,
            "missing_in_2025": missing_in_2025,
            "cv_volatility": float(cv_volatility),
            "norm_trend_slope": slope,
            "early_avg_2018_19": float(early_mean) if pd.notna(early_mean) else np.nan,
            "covid_avg_2020_21": float(covid_mean) if pd.notna(covid_mean) else np.nan,
            "recent_avg_2024_25": float(recent_mean) if pd.notna(recent_mean) else np.nan,
            "recent_vs_early_ratio": recent_vs_early_ratio,
            "covid_vs_early_ratio": covid_vs_early_ratio,
            "retention_2023_vs_2022": retention_2023_vs_2022,
            "peak_year": peak_year,
            "min_year": min_year,
        })

    profiles = pd.DataFrame(records).sort_values("total_cases_2018_2025", ascending=False).reset_index(drop=True)
    profiles.to_csv(PROCESSED_FILES["offence_profiles"], index=False)
    logger.info("Built offence profiles for %d offences -> %s", len(profiles), PROCESSED_FILES["offence_profiles"].name)
    return profiles


def build_crash_lag_features(crashes_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly backward-looking lag features for annual crash severity modeling (zero leakage)."""
    df = crashes_df.sort_values("year").reset_index(drop=True).copy()
    df["lag1_total_accidents"] = df["total_accidents"].shift(1)
    df["lag1_fatal_accidents"] = df["fatal_accidents"].shift(1)
    df["lag1_persons_killed"] = df["persons_killed"].shift(1)
    df["lag1_fatality_share_pct"] = df["fatality_share_pct"].shift(1)
    df["lag2_fatality_share_pct"] = df["fatality_share_pct"].shift(2)
    df["roll2_total_accidents"] = df["total_accidents"].shift(1).rolling(2).mean()
    df["roll2_fatality_share_pct"] = df["fatality_share_pct"].shift(1).rolling(2).mean()
    df["prev_yoy_total_pct"] = df["total_accidents"].shift(1).pct_change() * 100.0
    df["year_index"] = df["year"] - df["year"].min()
    df["is_covid_year_num"] = df["is_covid_year"].astype(int)
    # Note: binary target 'high_fatality_share' MUST be computed inside CV fold or via a documented fixed threshold
    return df


if __name__ == "__main__":
    build_offence_profiles()
