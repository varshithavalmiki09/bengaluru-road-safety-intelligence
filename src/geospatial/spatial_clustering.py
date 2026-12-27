"""Validated geospatial clustering (DBSCAN / Haversine) & Bengaluru context mapping.

IMPORTANT:
The four supplied raw datasets contain city-level aggregates with NO incident coordinates.
This module NEVER invents or synthesizes fake Bengaluru crash locations.
It provides:
  1. An honest city-level geographic context & data-readiness map.
  2. A production-ready DBSCAN (Haversine metric) clustering & validation engine
     that operates on genuine user-supplied geocoded CSVs (and is verified by unit tests).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from config import BENGALURU_BBOX, BENGALURU_CENTER, PROCESSED_FILES, THEME
from src.utils import get_logger

logger = get_logger(__name__)

EARTH_RADIUS_KM = 6371.0088


def validate_coordinates(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    bbox: Dict[str, float] | None = BENGALURU_BBOX,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate geographic coordinates and filter nulls/out-of-bounds points transparently."""
    work = df.copy()
    raw_count = len(work)
    work[lat_col] = pd.to_numeric(work[lat_col], errors="coerce")
    work[lon_col] = pd.to_numeric(work[lon_col], errors="coerce")

    missing_mask = work[lat_col].isna() | work[lon_col].isna()
    invalid_range_mask = (work[lat_col].abs() > 90) | (work[lon_col].abs() > 180)
    zero_island_mask = (work[lat_col] == 0) & (work[lon_col] == 0)

    valid_mask = (~missing_mask) & (~invalid_range_mask) & (~zero_island_mask)
    out_of_bbox = 0
    if bbox is not None:
        in_bbox = (
            work[lat_col].between(bbox["lat_min"], bbox["lat_max"])
            & work[lon_col].between(bbox["lon_min"], bbox["lon_max"])
        )
        out_of_bbox = int((valid_mask & ~in_bbox).sum())
        valid_mask = valid_mask & in_bbox

    cleaned = work[valid_mask].copy().reset_index(drop=True)
    summary = {
        "rows_input": int(raw_count),
        "rows_valid": int(len(cleaned)),
        "dropped_missing": int(missing_mask.sum()),
        "dropped_invalid_range": int(invalid_range_mask.sum()),
        "dropped_zero_island": int(zero_island_mask.sum()),
        "dropped_outside_bengaluru_bbox": out_of_bbox,
        "bbox_used": bbox,
    }
    return cleaned, summary


def suggest_dbscan_eps_km(coords_deg: np.ndarray, min_samples: int = 5) -> float:
    """Estimate a data-driven eps (km) using the k-distance 90th-percentile elbow heuristic."""
    if len(coords_deg) < max(min_samples + 1, 6):
        return 0.5
    coords_rad = np.radians(coords_deg)
    k = min(min_samples, len(coords_deg) - 1)
    nn = NearestNeighbors(n_neighbors=k, metric="haversine").fit(coords_rad)
    distances, _ = nn.kneighbors(coords_rad)
    k_dists_km = np.sort(distances[:, -1] * EARTH_RADIUS_KM)
    # Use upper-elbow heuristic capped smoothly
    eps_km = float(np.clip(np.percentile(k_dists_km, 90), 0.1, 5.0))
    return round(eps_km, 3)


def run_dbscan_haversine(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    eps_km: float | None = None,
    min_samples: int = 5,
    apply_bbox: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run Haversine DBSCAN spatial clustering on validated coordinates."""
    bbox = BENGALURU_BBOX if apply_bbox else None
    valid_df, val_summary = validate_coordinates(df, lat_col=lat_col, lon_col=lon_col, bbox=bbox)
    if valid_df.empty:
        return valid_df, pd.DataFrame(), {
            "status": "no_valid_points",
            "validation": val_summary,
        }

    coords_deg = valid_df[[lat_col, lon_col]].to_numpy(dtype=float)
    coords_rad = np.radians(coords_deg)

    if eps_km is None:
        eps_km = suggest_dbscan_eps_km(coords_deg, min_samples=min_samples)

    eps_rad = eps_km / EARTH_RADIUS_KM
    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    labels = model.fit_predict(coords_rad)
    valid_df["cluster_id"] = labels
    valid_df["is_noise"] = labels == -1

    clustered = valid_df[valid_df["cluster_id"] != -1]
    if clustered.empty:
        cluster_summary = pd.DataFrame(
            columns=["cluster_id", "point_count", "centroid_lat", "centroid_lon", "radius_approx_km"]
        )
    else:
        rows = []
        for cid, grp in clustered.groupby("cluster_id"):
            clat = float(grp[lat_col].mean())
            clon = float(grp[lon_col].mean())
            dlat = np.radians(grp[lat_col].to_numpy() - clat)
            dlon = np.radians(grp[lon_col].to_numpy() - clon)
            a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(clat)) * np.cos(np.radians(grp[lat_col].to_numpy())) * np.sin(dlon / 2) ** 2
            dists_km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            rows.append({
                "cluster_id": int(cid),
                "point_count": int(len(grp)),
                "centroid_lat": round(clat, 6),
                "centroid_lon": round(clon, 6),
                "radius_approx_km": round(float(dists_km.max()), 3),
                "mean_dist_from_centroid_km": round(float(dists_km.mean()), 3),
            })
        cluster_summary = pd.DataFrame(rows).sort_values("point_count", ascending=False).reset_index(drop=True)

    meta = {
        "status": "ok",
        "eps_km": float(eps_km),
        "min_samples": int(min_samples),
        "metric": "haversine",
        "n_clusters": int(len(cluster_summary)),
        "n_clustered_points": int(len(clustered)),
        "n_noise_points": int((labels == -1).sum()),
        "noise_share_pct": float((labels == -1).mean() * 100.0),
        "validation": val_summary,
    }
    return valid_df, cluster_summary, meta


def build_bengaluru_context_map() -> folium.Map:
    """Create an honest city-level Bengaluru reference map showing aggregate KPIs & bounding box."""
    crashes = pd.read_csv(PROCESSED_FILES["crashes_clean"])
    cf = pd.read_csv(PROCESSED_FILES["cases_fines_clean"])
    latest_c = crashes.loc[crashes["year"].idxmax()]
    latest_e = cf.loc[cf["year"].idxmax()]

    m = folium.Map(location=BENGALURU_CENTER, zoom_start=11, tiles="CartoDB positron", control_scale=True)

    # Validation bounding box rectangle (NOT crash pins!)
    bounds = [
        [BENGALURU_BBOX["lat_min"], BENGALURU_BBOX["lon_min"]],
        [BENGALURU_BBOX["lat_max"], BENGALURU_BBOX["lon_max"]],
    ]
    folium.Rectangle(
        bounds=bounds,
        color=THEME["accent"],
        weight=2,
        dash_array="6,6",
        fill=True,
        fill_color=THEME["accent"],
        fill_opacity=0.05,
        tooltip="Bengaluru coordinate validation bounding box (12.75–13.20°N, 77.40–77.80°E)",
    ).add_to(m)

    # Single honest city-level summary marker at Bengaluru reference centroid
    popup_html = f"""
    <div style="font-family:Segoe UI,sans-serif; width:260px;">
      <h4 style="margin:0 0 6px 0; color:#0F172A;">Bengaluru City-Level Aggregate</h4>
      <p style="margin:0 0 6px 0; font-size:12px; color:#475569;">
        <b>Data granularity:</b> City-wide annual totals only (no incident coordinates supplied).
      </p>
      <hr style="margin:6px 0;"/>
      <div style="font-size:12px; line-height:1.5;">
        <b>{int(latest_c['year'])} Crashes:</b> {int(latest_c['total_accidents']):,}<br/>
        <b>{int(latest_c['year'])} Fatal / Killed:</b> {int(latest_c['fatal_accidents']):,} / {int(latest_c['persons_killed']):,}<br/>
        <b>{int(latest_e['year'])} Traffic Cases:</b> {int(latest_e['total_cases_booked']):,}<br/>
        <b>{int(latest_e['year'])} Fines Collected:</b> INR {latest_e['total_fine_crores_inr']:.2f} Cr
      </div>
    </div>
    """
    folium.CircleMarker(
        location=BENGALURU_CENTER,
        radius=16,
        color=THEME["danger"],
        fill=True,
        fill_color=THEME["danger"],
        fill_opacity=0.65,
        popup=folium.Popup(popup_html, max_width=290),
        tooltip="Bengaluru City Centroid (City-Level Aggregate Summary)",
    ).add_to(m)
    return m


def build_hotspot_map(
    clustered_df: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> folium.Map:
    """Render interactive Folium HeatMap + DBSCAN cluster centroids for user-uploaded geocoded data."""
    center = [float(clustered_df[lat_col].mean()), float(clustered_df[lon_col].mean())]
    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron", control_scale=True)

    # Heatmap layer
    heat_data = clustered_df[[lat_col, lon_col]].values.tolist()
    hm_layer = folium.FeatureGroup(name="Density HeatMap", show=True)
    HeatMap(heat_data, radius=14, blur=18, min_opacity=0.35).add_to(hm_layer)
    hm_layer.add_to(m)

    # Sample individual points if large
    pts_layer = folium.FeatureGroup(name="Clustered Points (sample)", show=False)
    sample = clustered_df.sample(min(len(clustered_df), 1500), random_state=42)
    palette = THEME["palette"]
    for _, r in sample.iterrows():
        cid = int(r["cluster_id"])
        color = "#94A3B8" if cid == -1 else palette[cid % len(palette)]
        folium.CircleMarker(
            location=[float(r[lat_col]), float(r[lon_col])],
            radius=3,
            color=color,
            fill=True,
            fill_opacity=0.7,
        ).add_to(pts_layer)
    pts_layer.add_to(m)

    # Cluster centroids
    cent_layer = folium.FeatureGroup(name="DBSCAN Hotspot Centroids", show=True)
    for _, row in cluster_summary.iterrows():
        folium.CircleMarker(
            location=[row["centroid_lat"], row["centroid_lon"]],
            radius=max(6, min(22, 4 + np.sqrt(row["point_count"]))),
            color=THEME["primary"],
            weight=1.5,
            fill=True,
            fill_color=THEME["warning"],
            fill_opacity=0.8,
            tooltip=f"Cluster {int(row['cluster_id'])}: {int(row['point_count'])} records (~{row['radius_approx_km']:.2f} km radius)",
        ).add_to(cent_layer)
    cent_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
