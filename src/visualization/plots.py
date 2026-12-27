"""Generate publication-quality static Matplotlib/Seaborn figures for EDA, ML & reports."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, MODELS_DIR, PROCESSED_FILES, THEME
from src.utils import get_logger, load_json

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 10.5,
})


def _save(fig: plt.Figure, filename: str) -> Path:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved figure: %s", path.name)
    return path


def generate_eda_figures() -> List[Path]:
    """Generate all Phase 3 EDA visualizations from cleaned datasets."""
    saved: List[Path] = []
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    cf = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    off_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    off_wide = pd.read_csv(PROCESSED_FILES["offences_wide_clean"])
    dd_m = pd.read_csv(PROCESSED_FILES["drink_drive_monthly_clean"])
    int_11_25 = pd.read_csv(PROCESSED_FILES["integrated_annual"])

    # 1. Road crashes trend (2007-2025)
    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    ax1.bar(crashes["year"], crashes["non_fatal_accidents"], color="#93C5FD", label="Non-Fatal Crashes", width=0.72)
    ax1.bar(
        crashes["year"], crashes["fatal_accidents"],
        bottom=crashes["non_fatal_accidents"], color=THEME["danger"], label="Fatal Crashes", width=0.72
    )
    ax1.axvspan(2019.6, 2021.4, color="#FEF3C7", alpha=0.5, zorder=0, label="COVID-19 Years (2020–2021)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Recorded Crashes")
    ax1.set_title("Bengaluru Annual Road Crashes: Fatal vs. Non-Fatal (2007–2025)")
    ax1.set_xticks(crashes["year"])
    ax1.tick_params(axis="x", rotation=45)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    ax2 = ax1.twinx()
    ax2.plot(crashes["year"], crashes["fatality_share_pct"], color=THEME["primary"], marker="o", linewidth=2.2, label="Fatality Share (%)")
    ax2.set_ylabel("Fatal Share of Total Crashes (%)", color=THEME["primary"])
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", fontsize=9)
    saved.append(_save(fig, "01_crashes_trend_2007_2025.png"))

    # 2. Fatal crashes vs Persons Killed + YoY volatility
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(crashes["year"], crashes["fatal_accidents"], marker="o", color=THEME["danger"], linewidth=2.2, label="Fatal Crashes")
    axes[0].plot(crashes["year"], crashes["persons_killed"], marker="s", color=THEME["primary"], linewidth=2.0, linestyle="--", label="Persons Killed")
    axes[0].axvspan(2019.6, 2021.4, color="#FEF3C7", alpha=0.45)
    axes[0].set_title("Fatal Crashes & Persons Killed (2007–2025)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=45)

    colors_yoy = [THEME["danger"] if v > 0 else THEME["accent_alt"] for v in crashes["yoy_total_pct"].fillna(0)]
    axes[1].bar(crashes["year"].iloc[1:], crashes["yoy_total_pct"].iloc[1:], color=colors_yoy[1:])
    axes[1].axhline(0, color=THEME["primary"], linewidth=0.9)
    axes[1].set_title("Year-over-Year % Change in Total Crashes")
    axes[1].set_ylabel("YoY Change (%)")
    axes[1].tick_params(axis="x", rotation=45)
    saved.append(_save(fig, "02_fatalities_and_yoy_change.png"))

    # 3. Enforcement regime shift (Automation vs MV Act vs Towing) & Fine collection
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].stackplot(
        cf["year"],
        cf["automation_cases"] / 1e6,
        cf["mv_act_cases"] / 1e6,
        cf["towing_cases"] / 1e6,
        labels=["Automation (ITMS/Camera)", "M.V. Act (Manual/Other)", "Towing"],
        colors=[THEME["accent"], THEME["primary"], THEME["warning"]],
        alpha=0.88,
    )
    axes[0].set_title("Traffic Cases Booked by Enforcement Channel (2011–2025)")
    axes[0].set_ylabel("Cases Booked (Millions)")
    axes[0].set_xlabel("Year")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].set_xticks(cf["year"][::2])

    ax_f = axes[1]
    ax_f.bar(cf["year"], cf["total_fine_crores_inr"], color=THEME["accent_alt"], alpha=0.85, label="Total Fines (INR Cr)")
    ax_f.set_title("Total Fines Collected & Avg. Fine per Case (2011–2025)")
    ax_f.set_ylabel("Total Fines (INR Crores)", color=THEME["accent_alt"])
    ax_f.set_xlabel("Year")
    ax_f.set_xticks(cf["year"][::2])
    ax_f2 = ax_f.twinx()
    ax_f2.plot(cf["year"], cf["avg_fine_per_case_inr"], color=THEME["danger"], marker="D", linewidth=2.2, label="Avg Fine/Case (INR)")
    ax_f2.set_ylabel("Average Fine per Case (INR)", color=THEME["danger"])
    ax_f2.grid(False)
    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, facecolor="white")
    saved.append(_save(fig, "03_enforcement_shift_and_fines.png"))

    # 4. Top 12 traffic offences (2018-2025 cumulative) & category breakdown
    top12 = (
        off_long.groupby("offence_type", as_index=False)["cases"]
        .sum()
        .sort_values("cases", ascending=False)
        .head(12)
        .sort_values("cases", ascending=True)
    )
    cats = (
        off_long.groupby("offence_category", as_index=False)["cases"]
        .sum()
        .sort_values("cases", ascending=True)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    axes[0].barh(top12["offence_type"], top12["cases"] / 1e6, color=THEME["accent"])
    axes[0].set_title("Top 12 Recorded Traffic Offences (2018–2025)")
    axes[0].set_xlabel("Cumulative Cases (Millions)")

    axes[1].barh(cats["offence_category"], cats["cases"] / 1e6, color=THEME["primary"])
    axes[1].set_title("Offences by Thematic Safety Category (2018–2025)")
    axes[1].set_xlabel("Cumulative Cases (Millions)")
    plt.tight_layout()
    saved.append(_save(fig, "04_top_offences_and_categories.png"))

    # 5. Heatmap of Top 15 offences over time (row-normalized to show reporting/regime shifts)
    top15_names = (
        off_long.groupby("offence_type")["cases"].sum().sort_values(ascending=False).head(15).index.tolist()
    )
    piv = off_long[off_long["offence_type"].isin(top15_names)].pivot(
        index="offence_type", columns="year", values="cases"
    ).loc[top15_names]
    piv_norm = piv.div(piv.max(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    sns.heatmap(
        piv_norm, cmap="YlGnBu", annot=(piv / 1e5).round(1), fmt="g",
        linewidths=0.4, cbar_kws={"label": "Relative Intensity (Row Max = 1.0)"},
        ax=ax, mask=piv.isna()
    )
    ax.set_title("Top 15 Traffic Offences Heatmap (Annotations in Lakhs; Blank = Not Reported)")
    ax.set_ylabel("")
    saved.append(_save(fig, "05_offences_heatmap_2018_2025.png"))

    # 6. Monthly Drink & Drive seasonality (2016–2018)
    dd_obs = dd_m[~dd_m["is_missing"]].copy()
    month_order = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for yr, color in [(2016, THEME["accent"]), (2017, THEME["danger"]), (2018, THEME["primary"])]:
        sub = dd_obs[dd_obs["year"] == yr].set_index("month").reindex(month_order).dropna(subset=["cases"])
        ax.plot(sub.index, sub["cases"], marker="o", linewidth=2.2, color=color, label=str(yr) + (" (Jan–Feb only)" if yr == 2018 else ""))
    ax.set_title("Monthly Drink & Drive Enforcement Cases (2016–2018)")
    ax.set_ylabel("Cases Booked")
    ax.tick_params(axis="x", rotation=35)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend()
    saved.append(_save(fig, "06_drink_drive_monthly_2016_2018.png"))

    # 7. Integrated Correlation Heatmap (2011–2025, clearly non-causal)
    cols = {
        "total_accidents": "Total Crashes",
        "fatal_accidents": "Fatal Crashes",
        "persons_killed": "Persons Killed",
        "fatality_share_pct": "Fatality Share %",
        "total_cases_booked": "Total Cases",
        "automation_case_share_pct": "Automation %",
        "mv_act_case_share_pct": "Manual MV %",
        "towing_cases": "Towing Cases",
        "total_fine_crores_inr": "Fines (Cr)",
        "avg_fine_per_case_inr": "Avg Fine/Case",
    }
    corr = int_11_25[list(cols.keys())].rename(columns=cols).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax)
    ax.set_title("Spearman Correlation Matrix: Crashes & Enforcement (2011–2025, Non-Causal)")
    saved.append(_save(fig, "07_correlation_heatmap_non_causal.png"))

    # 8. Distribution & boxplots (crash periods & offence skew)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    period_order = ["2007–2015", "2016–2019", "2020–2021 (COVID)", "2022–2025 (Post-COVID)"]
    sns.boxplot(data=crashes, x="period", y="fatality_share_pct", hue="period", order=period_order, palette="Set2", legend=False, ax=axes[0])
    sns.stripplot(data=crashes, x="period", y="fatality_share_pct", order=period_order, color=THEME["primary"], size=6, ax=axes[0])
    axes[0].set_title("Fatality Share (%) by Period (2007–2025)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Fatal / Total Crashes (%)")
    axes[0].tick_params(axis="x", rotation=18)

    log_totals = np.log10(off_wide["row_sum_2018_2025"].clip(lower=1))
    axes[1].hist(log_totals, bins=12, color=THEME["accent"], edgecolor="white", alpha=0.9)
    axes[1].set_title("Distribution of 8-Year Offence Totals (log10 Scale, N=40)")
    axes[1].set_xlabel("log10(Cumulative Cases, 2018–2025)")
    axes[1].set_ylabel("Number of Offence Types")
    saved.append(_save(fig, "08_distributions_severity_and_offences.png"))

    return saved


def generate_ml_figures() -> List[Path]:
    """Generate ML evaluation figures once models have finished training."""
    saved: List[Path] = []
    metrics_path = MODELS_DIR / "ml_evaluation_report.json"
    if not metrics_path.exists():
        logger.warning("ML evaluation report missing; skipping ML figures.")
        return saved

    report = load_json(metrics_path)

    # 9. Model A: Severity Classification Comparison & Confusion Matrix
    clf_res = report["model_a_severity_classification"]["models"]
    names = list(clf_res.keys())
    f1s = [clf_res[n]["macro_f1"] for n in names]
    accs = [clf_res[n]["accuracy"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, f1s, width=0.35, color=THEME["accent"], label="Macro F1")
    axes[0].bar(x + 0.18, accs, width=0.35, color=THEME["primary"], label="Accuracy")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Model A: High-Fatality-Share Year Classification (LOOCV, N=17)")
    axes[0].legend()

    best_name = report["model_a_severity_classification"]["best_model"]
    cm = np.array(clf_res[best_name]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Lower Share", "Higher Share"], yticklabels=["Lower Share", "Higher Share"], ax=axes[1])
    axes[1].set_title(f"Confusion Matrix — {best_name}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    saved.append(_save(fig, "09_model_a_classification.png"))

    # 10. Model C: Offence Clustering PCA Scatter
    clust_csv = PROCESSED_FILES["offence_profiles"].parent / "offence_clusters.csv"
    if clust_csv.exists():
        cdf = pd.read_csv(clust_csv)
        fig, ax = plt.subplots(figsize=(10.5, 6))
        sns.scatterplot(
            data=cdf, x="pca_1", y="pca_2", hue="cluster_label",
            size="log10_total_cases", sizes=(45, 380), palette="Set1", alpha=0.88, ax=ax
        )
        # Annotate top 8 offences by volume
        for _, r in cdf.nlargest(8, "total_cases_2018_2025").iterrows():
            ax.text(r["pca_1"] + 0.08, r["pca_2"] + 0.06, r["offence_type"][:24], fontsize=7.8, color="#1E293B")
        ax.set_title("Model C: Traffic Offence Behavioral Clusters (K-Means + PCA, N=40)")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
        saved.append(_save(fig, "10_model_c_offence_clusters.png"))

    # 11. Model E: Crash Forecast (Actual + Walk-Forward + Horizon Forecast)
    fc_csv = MODELS_DIR / "crash_forecast_results.csv"
    if fc_csv.exists():
        fc = pd.read_csv(fc_csv)
        fig, ax = plt.subplots(figsize=(11, 4.9))
        hist = fc[fc["series"] == "actual"]
        proj = fc[fc["series"] == "forecast"]
        ax.plot(hist["year"], hist["total_accidents"], marker="o", color=THEME["primary"], linewidth=2.3, label="Actual Total Crashes")
        ax.plot(proj["year"], proj["total_accidents"], marker="s", color=THEME["accent"], linestyle="--", linewidth=2.3, label="Forecast (Best Model)")
        if "lower_95" in proj.columns and proj["lower_95"].notna().any():
            ax.fill_between(proj["year"], proj["lower_95"], proj["upper_95"], color=THEME["accent"], alpha=0.18, label="Approx. 95% Interval")
        ax.axvspan(2019.6, 2021.4, color="#FEF3C7", alpha=0.4, label="COVID-19 Years")
        ax.set_title("Model E: Bengaluru Total Road Crashes — Historical & 3-Year Forecast")
        ax.set_ylabel("Recorded Total Crashes")
        ax.set_xlabel("Year")
        ax.legend(loc="upper right")
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        saved.append(_save(fig, "11_model_e_crash_forecast.png"))

    return saved


if __name__ == "__main__":
    generate_eda_figures()
    generate_ml_figures()
