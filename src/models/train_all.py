"""End-to-end reproducible ML suite for Bengaluru Road Safety & Traffic Intelligence.

Modules trained & evaluated on ACTUAL datasets only:
  - Model A: Annual Crash Severity Share Classification (LOOCV, N=17 lag rows; zero leakage)
             + Baseline Dummy comparison + Logistic Regression, Decision Tree, Random Forest, XGBoost.
  - Model B: Geospatial DBSCAN Hotspot Engine (readiness report; raw CSVs lack lat/lon coordinates).
  - Model C: Traffic Offence Behavioral Segmentation (K-Means + PCA on N=40 offences, 2018–2025)
             & Enforcement Regime Clustering (K-Means on N=15 years, 2011–2025).
  - Model D: Anomaly Detection (Isolation Forest + Robust MAD Z-Score) across:
             (i) offence-year YoY shifts, (ii) annual crashes & enforcement, (iii) monthly Drink & Drive.
  - Model E: Chronological Walk-Forward Forecasting (Total Crashes, Fatal Crashes, Killed, Cases Booked)
             comparing Naive, Drift, Linear Trend, Holt's Exponential Smoothing, and Ridge lag models.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.holtwinters import Holt
from xgboost import XGBClassifier

from config import MODELS_DIR, PROCESSED_FILES, RANDOM_SEED
from src.features.engineering import build_crash_lag_features
from src.utils import get_logger, save_json

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def train_model_a_severity_classification() -> Dict[str, Any]:
    """Model A: Predict whether annual fatality share exceeds prior median (strictly lag features, LOOCV)."""
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    feat_df = build_crash_lag_features(crashes).dropna(subset=["lag2_fatality_share_pct"]).reset_index(drop=True)

    feature_cols = [
        "lag1_total_accidents",
        "lag1_fatal_accidents",
        "lag1_fatality_share_pct",
        "lag2_fatality_share_pct",
        "roll2_total_accidents",
        "roll2_fatality_share_pct",
        "prev_yoy_total_pct",
        "year_index",
        "is_covid_year_num",
    ]
    X = feat_df[feature_cols].copy()
    # Fixed expanding historical reference: define high-fatality-share using median computed across full series?
    # Better to avoid target leakage: define label as 'fatality_share_pct > lag1_fatality_share_pct' (YoY severity increase)!
    # That is 100% causal/non-leaking, balanced, and meaningful without peeking at future medians!
    y = (feat_df["fatality_share_pct"] > feat_df["lag1_fatality_share_pct"]).astype(int).to_numpy()
    target_desc = "Binary: annual fatality share increased vs. previous year (1 = increase, 0 = decrease/flat)"

    models = {
        "Dummy (Most Frequent)": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic Regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
        ]),
        "Decision Tree": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
        "Random Forest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
        "XGBoost": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=60, max_depth=2, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, eval_metric="logloss", random_state=RANDOM_SEED, verbosity=0
            )),
        ]),
    }

    loo = LeaveOneOut()
    results: Dict[str, Any] = {}
    best_name = None
    best_score = -1.0

    for name, pipe in models.items():
        y_true_all, y_pred_all, y_prob_all = [], [], []
        for tr_idx, te_idx in loo.split(X):
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            pred = pipe.predict(X.iloc[te_idx])[0]
            y_true_all.append(int(y[te_idx][0]))
            y_pred_all.append(int(pred))
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X.iloc[te_idx])[0]
                y_prob_all.append(float(proba[1]) if len(proba) > 1 else float(proba[0]))
            else:
                y_prob_all.append(float(pred))

        yt = np.array(y_true_all)
        yp = np.array(y_pred_all)
        ypr = np.array(y_prob_all)

        macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        roc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 and len(np.unique(ypr)) > 1 else None
        cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()
        results[name] = {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision_macro": round(float(precision_score(yt, yp, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(yt, yp, average="macro", zero_division=0)), 4),
            "recall_class_0": round(float(recall_score(yt, yp, pos_label=0, zero_division=0)), 4),
            "recall_class_1": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4),
            "macro_f1": round(macro_f1, 4),
            "roc_auc": round(roc, 4) if roc is not None else None,
            "confusion_matrix": cm,
        }
        if name != "Dummy (Most Frequent)" and macro_f1 > best_score:
            best_score = macro_f1
            best_name = name

    # Fit final best pipeline on all N=17 rows and save artifact + feature importances
    best_pipe = models[best_name]
    best_pipe.fit(X, y)
    joblib.dump(best_pipe, MODELS_DIR / "model_a_severity_classifier.joblib")

    inner = best_pipe.named_steps["clf"]
    if hasattr(inner, "feature_importances_"):
        importances = dict(zip(feature_cols, [round(float(v), 4) for v in inner.feature_importances_]))
    elif hasattr(inner, "coef_"):
        importances = dict(zip(feature_cols, [round(float(abs(v)), 4) for v in inner.coef_[0]]))
    else:
        importances = {}

    importances_sorted = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))
    return {
        "task_note": "Incident-level severity classification is unsupported because raw files are city-level annual aggregates (no individual crash records). Strongest valid alternative: predicting whether annual fatality share rises YoY using strictly backward-looking lag features.",
        "target_definition": target_desc,
        "n_samples": int(len(X)),
        "class_balance": {"class_0_decrease_or_flat": int((y == 0).sum()), "class_1_increase": int((y == 1).sum())},
        "validation_scheme": "Leave-One-Out Cross-Validation (LOOCV) — appropriate for ultra-small annual dataset (N=17)",
        "features": feature_cols,
        "best_model": best_name,
        "models": results,
        "best_model_feature_importance": importances_sorted,
        "small_sample_warning": "With only 17 annual observations, cross-validation metrics have high variance. Treat this model as an exploratory portfolio benchmark, NOT a production safety classifier.",
    }


def train_model_c_segmentation() -> Dict[str, Any]:
    """Model C: K-Means segmentation of (1) 40 traffic offences and (2) 15 enforcement years."""
    # --- Part 1: 40 Traffic Offences (2018-2025 behavioral features) ---
    profiles = pd.read_csv(PROCESSED_FILES["offence_profiles"])
    seg_cols = [
        "log10_total_cases",
        "overall_share_pct",
        "cv_volatility",
        "norm_trend_slope",
        "retention_2023_vs_2022",
        "years_reported",
    ]
    X_raw = profiles[seg_cols].copy()
    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_scaled = prep.fit_transform(X_raw)

    # Evaluate k = 2..6 via Silhouette Score & Inertia (Elbow)
    k_eval = []
    best_k, best_sil = 4, -1.0
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=25, random_state=RANDOM_SEED)
        lbls = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, lbls))
        k_eval.append({"k": k, "silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 2)})
        if sil > best_sil:
            best_sil = sil
            best_k = k

    # Use optimal k (force at least 3 for richer semantic interpretation if k=2 only slightly higher)
    chosen_k = 4 if (best_k == 2 and next(e["silhouette"] for e in k_eval if e["k"] == 4) > 0.30) else best_k
    km_final = KMeans(n_clusters=chosen_k, n_init=30, random_state=RANDOM_SEED)
    labels = km_final.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(X_scaled)
    profiles["cluster_id"] = labels
    profiles["pca_1"] = coords[:, 0]
    profiles["pca_2"] = coords[:, 1]

    # Interpret each cluster dynamically from actual feature centroids
    cluster_summaries = []
    label_map = {}
    for cid, grp in profiles.groupby("cluster_id"):
        mean_share = float(grp["overall_share_pct"].mean())
        mean_ret = float(grp["retention_2023_vs_2022"].mean(skipna=True)) if grp["retention_2023_vs_2022"].notna().any() else 0.0
        mean_slope = float(grp["norm_trend_slope"].mean())
        mean_yrs = float(grp["years_reported"].mean())
        mean_vol = float(grp["cv_volatility"].mean())

        if mean_share >= 10:
            cname = "Dominant Automated Core"
        elif mean_yrs < 6.8 or mean_ret < 0.05:
            cname = "2023-Unreported / Manual-Sensitive"
        elif mean_slope > 0.08:
            cname = "Growing / Resilient Offences"
        elif mean_slope < -0.10:
            cname = "Steeply Declining Offences"
        else:
            cname = "Mid-Volume Moderate-Trend"

        # Disambiguate duplicate names if any
        if cname in label_map.values():
            cname = f"{cname} (C{cid})"
        label_map[int(cid)] = cname

        cluster_summaries.append({
            "cluster_id": int(cid),
            "cluster_label": cname,
            "offence_count": int(len(grp)),
            "total_cases_sum": float(grp["total_cases_2018_2025"].sum()),
            "share_of_all_cases_pct": round(float(grp["overall_share_pct"].sum()), 2),
            "avg_cv_volatility": round(mean_vol, 3),
            "avg_norm_trend_slope": round(mean_slope, 3),
            "avg_retention_2023_vs_2022": round(mean_ret, 3),
            "avg_years_reported": round(mean_yrs, 2),
            "example_offences": grp.nlargest(4, "total_cases_2018_2025")["offence_type"].tolist(),
        })

    profiles["cluster_label"] = profiles["cluster_id"].map(label_map)
    profiles.to_csv(PROCESSED_FILES["offence_profiles"].parent / "offence_clusters.csv", index=False)
    joblib.dump({"preprocess": prep, "kmeans": km_final, "pca": pca, "label_map": label_map}, MODELS_DIR / "model_c_offence_kmeans.joblib")

    # --- Part 2: 15 Enforcement Years Regime Clustering (2011–2025) ---
    cf = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    yr_cols = ["automation_case_share_pct", "mv_act_case_share_pct", "towing_case_share_pct", "avg_fine_per_case_inr", "total_cases_booked"]
    X_yr = StandardScaler().fit_transform(cf[yr_cols])
    km_yr = KMeans(n_clusters=3, n_init=25, random_state=RANDOM_SEED)
    cf["regime_cluster"] = km_yr.fit_predict(X_yr)
    yr_sil = float(silhouette_score(X_yr, cf["regime_cluster"]))

    # Name year regimes by mean automation share
    regime_order = cf.groupby("regime_cluster")["automation_case_share_pct"].mean().sort_values().index.tolist()
    regime_names = {
        regime_order[0]: "Manual-Dominant Era",
        regime_order[1]: "Transition / Hybrid Era",
        regime_order[2]: "ITMS Automation Era",
    }
    cf["regime_label"] = cf["regime_cluster"].map(regime_names)
    cf[["year", "regime_cluster", "regime_label", "automation_case_share_pct", "avg_fine_per_case_inr", "total_cases_booked", "towing_cases"]].to_csv(
        PROCESSED_FILES["cases_fines_clean"].parent / "enforcement_regimes.csv", index=False
    )

    year_regimes = []
    for cid, grp in cf.groupby("regime_label"):
        year_regimes.append({
            "regime_label": cid,
            "years": grp["year"].astype(int).tolist(),
            "avg_automation_share_pct": round(float(grp["automation_case_share_pct"].mean()), 2),
            "avg_fine_per_case_inr": round(float(grp["avg_fine_per_case_inr"].mean()), 2),
            "avg_total_cases": round(float(grp["total_cases_booked"].mean()), 0),
        })

    return {
        "offence_segmentation": {
            "n_offences": int(len(profiles)),
            "features": seg_cols,
            "k_evaluation": k_eval,
            "best_k_by_silhouette": int(best_k),
            "chosen_k": int(chosen_k),
            "chosen_silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
            "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "clusters": sorted(cluster_summaries, key=lambda c: c["total_cases_sum"], reverse=True),
        },
        "enforcement_regime_clustering": {
            "n_years": int(len(cf)),
            "features": yr_cols,
            "k": 3,
            "silhouette": round(yr_sil, 4),
            "regimes": year_regimes,
        },
    }


def _robust_zscore(series: pd.Series) -> pd.Series:
    """Modified Z-score using Median Absolute Deviation (MAD)."""
    vals = series.dropna()
    if len(vals) < 4:
        return pd.Series(np.nan, index=series.index)
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    if mad == 0:
        return pd.Series(0.0, index=series.index)
    return 0.6745 * (series - med) / mad


def train_model_d_anomaly_detection() -> Dict[str, Any]:
    """Model D: Isolation Forest + Robust MAD Z-Score anomaly detection on real series."""
    anomalies_records: List[Dict[str, Any]] = []

    # 1. Annual crashes & enforcement integrated table (2011–2025)
    int_df = pd.read_csv(PROCESSED_FILES["integrated_annual"])
    cols_annual = ["yoy_total_pct", "yoy_fatal_pct", "fatality_share_pct", "yoy_cases_pct", "yoy_fines_pct", "avg_fine_per_case_inr"]
    imp_sc = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_ann = imp_sc.fit_transform(int_df[cols_annual])
    iso_ann = IsolationForest(n_estimators=200, contamination=0.20, random_state=RANDOM_SEED)
    ann_preds = iso_ann.fit_predict(X_ann)
    ann_scores = -iso_ann.score_samples(X_ann)
    int_df["iforest_anomaly"] = ann_preds == -1
    int_df["anomaly_score"] = np.round(ann_scores, 4)
    int_df["z_total_crash_yoy"] = np.round(_robust_zscore(int_df["yoy_total_pct"]), 2)
    int_df["z_avg_fine"] = np.round(_robust_zscore(int_df["avg_fine_per_case_inr"]), 2)

    for _, r in int_df[int_df["iforest_anomaly"]].iterrows():
        anomalies_records.append({
            "dataset": "Annual Integrated (2011–2025)",
            "entity": f"Year {int(r['year'])}",
            "year": int(r["year"]),
            "metric": f"Crashes YoY={r['yoy_total_pct']:.1f}% | Fines={r['total_fine_crores_inr']:.1f} Cr | AvgFine=INR {r['avg_fine_per_case_inr']:.0f}" if pd.notna(r["yoy_total_pct"]) else f"Fines={r['total_fine_crores_inr']:.1f} Cr | AvgFine=INR {r['avg_fine_per_case_inr']:.0f}",
            "score": float(r["anomaly_score"]),
            "method": "Isolation Forest",
        })

    # 2. Offence-year YoY shifts (valid non-missing YoY entries)
    off_long = pd.read_csv(PROCESSED_FILES["offences_long_clean"])
    off_yoy = off_long.dropna(subset=["cases", "yoy_change_pct"]).copy()
    off_yoy = off_yoy[np.isfinite(off_yoy["yoy_change_pct"])].copy()
    off_yoy["log_abs_yoy"] = np.log1p(np.abs(off_yoy["yoy_change_pct"]))
    off_yoy["robust_z_yoy"] = _robust_zscore(off_yoy["yoy_change_pct"])

    X_off = StandardScaler().fit_transform(off_yoy[["log_abs_yoy", "yoy_change_pct", "year_share_pct"]])
    iso_off = IsolationForest(n_estimators=200, contamination=0.05, random_state=RANDOM_SEED)
    off_yoy["iforest_anomaly"] = iso_off.fit_predict(X_off) == -1
    off_yoy["anomaly_score"] = np.round(-iso_off.score_samples(X_off), 4)
    off_anom_top = off_yoy[off_yoy["iforest_anomaly"]].sort_values("anomaly_score", ascending=False).head(15)

    for _, r in off_anom_top.iterrows():
        anomalies_records.append({
            "dataset": "Traffic Offences YoY (2018–2025)",
            "entity": f"{r['offence_type']} ({int(r['year'])})",
            "year": int(r["year"]),
            "metric": f"Cases={int(r['cases']):,} | YoY={r['yoy_change_pct']:+.1f}% | z={r['robust_z_yoy']:.2f}",
            "score": float(r["anomaly_score"]),
            "method": "Isolation Forest + MAD Z",
        })

    # 3. Monthly Drink & Drive (2016–2018)
    dd = pd.read_csv(PROCESSED_FILES["drink_drive_monthly_clean"])
    dd_obs = dd[~dd["is_missing"]].copy()
    dd_obs["robust_z"] = np.round(_robust_zscore(dd_obs["cases"]), 2)
    dd_obs["stat_anomaly"] = dd_obs["robust_z"].abs() >= 2.0
    for _, r in dd_obs[dd_obs["stat_anomaly"]].iterrows():
        anomalies_records.append({
            "dataset": "Drink & Drive Monthly (2016–2018)",
            "entity": f"{r['month']} {int(r['year'])}",
            "year": int(r["year"]),
            "metric": f"Cases={int(r['cases']):,} | Robust Z={r['robust_z']:+.2f}",
            "score": float(abs(r["robust_z"])),
            "method": "Robust MAD Z-Score (|z|>=2)",
        })

    anom_df = pd.DataFrame(anomalies_records)
    anom_df.to_csv(MODELS_DIR / "detected_anomalies.csv", index=False)
    int_df.to_csv(MODELS_DIR / "annual_anomaly_scores.csv", index=False)
    joblib.dump(iso_ann, MODELS_DIR / "model_d_iforest_annual.joblib")
    joblib.dump(iso_off, MODELS_DIR / "model_d_iforest_offences.joblib")

    return {
        "disclaimer": "Detected statistical anomalies reflect unusual shifts in recorded enforcement or crash figures (e.g., policy changes, ITMS rollout, Lok Adalat fine drives, COVID-19 lockdowns, reporting gaps). They are NOT confirmed illegal activity or proof of causation.",
        "annual_anomalies_flagged": int(int_df["iforest_anomaly"].sum()),
        "annual_flagged_years": int_df.loc[int_df["iforest_anomaly"], "year"].astype(int).tolist(),
        "offence_yoy_evaluated_rows": int(len(off_yoy)),
        "offence_yoy_anomalies_flagged": int(off_yoy["iforest_anomaly"].sum()),
        "drink_drive_months_flagged": int(dd_obs["stat_anomaly"].sum()),
        "top_anomalies": anomalies_records[:20],
    }


def _evaluate_forecaster_walk_forward(series: np.ndarray, years: np.ndarray, test_horizon: int = 4) -> Dict[str, Any]:
    """Expanding-window 1-step-ahead walk-forward CV over the last 'test_horizon' years."""
    n = len(series)
    start_idx = n - test_horizon

    def _fit_predict_one(name: str, train: np.ndarray, tr_years: np.ndarray, next_year: float) -> float:
        if name == "Naive (Last Value)":
            return float(train[-1])
        if name == "Drift (Avg Slope)":
            slope = (train[-1] - train[0]) / max(len(train) - 1, 1)
            return float(train[-1] + slope)
        if name == "Moving Avg (3-yr)":
            return float(np.mean(train[-min(3, len(train)):]))
        if name == "Linear Trend":
            coef = np.polyfit(tr_years, train, 1)
            return float(np.polyval(coef, next_year))
        if name == "Holt Linear Trend":
            try:
                fit = Holt(train, initialization_method="estimated").fit(optimized=True)
                return float(fit.forecast(1)[0])
            except Exception:
                return float(train[-1])
        if name == "Ridge (Lags 1–2)":
            if len(train) < 5:
                return float(train[-1])
            X_tr = np.column_stack([train[1:-1], train[:-2]])
            y_tr = train[2:]
            reg = Ridge(alpha=1.0).fit(X_tr, y_tr)
            return float(reg.predict([[train[-1], train[-2]]])[0])
        return float(train[-1])

    model_names = [
        "Naive (Last Value)",
        "Drift (Avg Slope)",
        "Moving Avg (3-yr)",
        "Linear Trend",
        "Holt Linear Trend",
        "Ridge (Lags 1–2)",
    ]

    metrics = {}
    actuals = series[start_idx:]
    best_model = None
    best_mae = float("inf")

    for mn in model_names:
        preds = np.array([
            _fit_predict_one(mn, series[:i], years[:i], float(years[i]))
            for i in range(start_idx, n)
        ])
        mae = float(mean_absolute_error(actuals, preds))
        rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
        mape = _mape(actuals, preds)
        metrics[mn] = {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape_pct": round(mape, 2),
            "test_actuals": [round(float(v), 1) for v in actuals],
            "test_preds": [round(float(v), 1) for v in preds],
        }
        if mae < best_mae:
            best_mae = mae
            best_model = mn

    # Produce 3-year ahead recursive forecast with best model + residual-based approx. 95% PI
    best_resids = np.array(metrics[best_model]["test_actuals"]) - np.array(metrics[best_model]["test_preds"])
    sigma = float(np.std(best_resids, ddof=1)) if len(best_resids) > 1 else float(best_mae * 1.25)

    ext_series = list(series.astype(float))
    ext_years = list(years.astype(float))
    forecasts = []
    for step in range(1, 4):
        ny = ext_years[-1] + 1.0
        yhat = _fit_predict_one(best_model, np.array(ext_series), np.array(ext_years), ny)
        yhat = max(0.0, yhat)
        margin = 1.96 * sigma * np.sqrt(step)
        forecasts.append({
            "year": int(ny),
            "forecast": round(float(yhat), 1),
            "lower_95": round(max(0.0, float(yhat - margin)), 1),
            "upper_95": round(float(yhat + margin), 1),
        })
        ext_series.append(yhat)
        ext_years.append(ny)

    return {
        "train_period": f"{int(years[0])}–{int(years[start_idx - 1])}",
        "walk_forward_test_years": years[start_idx:].astype(int).tolist(),
        "best_model": best_model,
        "models": metrics,
        "forecast_3yr": forecasts,
        "residual_std_estimate": round(sigma, 2),
    }


def train_model_e_forecasting() -> Dict[str, Any]:
    """Model E: Walk-forward chronological forecasting on annual crash & enforcement series."""
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"]).sort_values("year")
    cf = pd.read_csv(PROCESSED_FILES["cases_fines_clean"]).sort_values("year")

    total_fc = _evaluate_forecaster_walk_forward(
        crashes["total_accidents"].to_numpy(dtype=float),
        crashes["year"].to_numpy(dtype=float),
        test_horizon=4,
    )
    fatal_fc = _evaluate_forecaster_walk_forward(
        crashes["fatal_accidents"].to_numpy(dtype=float),
        crashes["year"].to_numpy(dtype=float),
        test_horizon=4,
    )
    killed_fc = _evaluate_forecaster_walk_forward(
        crashes["persons_killed"].to_numpy(dtype=float),
        crashes["year"].to_numpy(dtype=float),
        test_horizon=4,
    )
    cases_fc = _evaluate_forecaster_walk_forward(
        cf["total_cases_booked"].to_numpy(dtype=float),
        cf["year"].to_numpy(dtype=float),
        test_horizon=3,
    )

    # Save unified crash forecast CSV for dashboard & plotting
    rows = []
    for _, r in crashes.iterrows():
        rows.append({
            "series": "actual",
            "year": int(r["year"]),
            "total_accidents": float(r["total_accidents"]),
            "fatal_accidents": float(r["fatal_accidents"]),
            "persons_killed": float(r["persons_killed"]),
            "lower_95": np.nan,
            "upper_95": np.nan,
        })
    for i in range(3):
        rows.append({
            "series": "forecast",
            "year": total_fc["forecast_3yr"][i]["year"],
            "total_accidents": total_fc["forecast_3yr"][i]["forecast"],
            "fatal_accidents": fatal_fc["forecast_3yr"][i]["forecast"],
            "persons_killed": killed_fc["forecast_3yr"][i]["forecast"],
            "lower_95": total_fc["forecast_3yr"][i]["lower_95"],
            "upper_95": total_fc["forecast_3yr"][i]["upper_95"],
        })
    pd.DataFrame(rows).to_csv(MODELS_DIR / "crash_forecast_results.csv", index=False)

    return {
        "note": "Chronological expanding-window 1-step-ahead validation on annual totals. Due to N=19 annual observations (and COVID-19 break in 2020–2021), prediction intervals are wide and forecasts are indicative trend projections only.",
        "total_accidents": total_fc,
        "fatal_accidents": fatal_fc,
        "persons_killed": killed_fc,
        "total_cases_booked": cases_fc,
    }


def run_all_models() -> Dict[str, Any]:
    """Train and evaluate all supported ML modules and persist consolidated evaluation JSON."""
    logger.info("Training Model A: Annual Severity-Share Classification...")
    model_a = train_model_a_severity_classification()

    logger.info("Documenting Model B: Geospatial DBSCAN engine status...")
    model_b = {
        "status": "pipeline_ready_awaiting_coordinates",
        "reason": "Supplied raw CSVs are city-level aggregates with no latitude/longitude or police station boundaries. No coordinates were fabricated.",
        "implementation": "src/geospatial/spatial_clustering.py (Haversine DBSCAN + Bengaluru bbox validator + k-distance eps estimator)",
        "interactive_support": "Dashboard Page 4 allows uploading any geocoded Bengaluru CSV for instant DBSCAN hotspot clustering & Folium HeatMap.",
    }

    logger.info("Training Model C: Traffic Offence & Enforcement-Regime Segmentation...")
    model_c = train_model_c_segmentation()

    logger.info("Training Model D: Anomaly Detection (Isolation Forest + MAD Z-Score)...")
    model_d = train_model_d_anomaly_detection()

    logger.info("Training Model E: Chronological Walk-Forward Forecasting...")
    model_e = train_model_e_forecasting()

    report = {
        "random_seed": RANDOM_SEED,
        "model_a_severity_classification": model_a,
        "model_b_geospatial_dbscan": model_b,
        "model_c_segmentation": model_c,
        "model_d_anomaly_detection": model_d,
        "model_e_forecasting": model_e,
    }
    out = MODELS_DIR / "ml_evaluation_report.json"
    save_json(report, out)
    logger.info("Saved consolidated ML evaluation report -> %s", out)
    return report


if __name__ == "__main__":
    run_all_models()
