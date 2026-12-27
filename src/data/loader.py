"""Safe loading and schema inspection for raw Bengaluru traffic & road safety datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import pandas as pd

from config import RAW_FILES, RAW_FILE_NOTES
from src.utils import get_logger

logger = get_logger(__name__)


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Load a raw CSV preserving literal strings and checking existence."""
    if not path.exists():
        raise FileNotFoundError(f"Expected raw dataset not found: {path.name}")
    df = pd.read_csv(path, dtype=str, keep_default_na=True, na_values=["", "NA", "N/A", "null", "NULL"])
    logger.info("Loaded raw file '%s' (%d rows x %d cols)", path.name, len(df), len(df.columns))
    return df


def load_all_raw_datasets() -> Dict[str, pd.DataFrame]:
    """Load all four raw datasets keyed by logical dataset name."""
    return {name: load_raw_csv(path) for name, path in RAW_FILES.items()}


def inspect_raw_datasets(raw_dfs: Dict[str, pd.DataFrame] | None = None) -> Dict[str, Any]:
    """Generate a structural inventory of all raw datasets."""
    if raw_dfs is None:
        raw_dfs = load_all_raw_datasets()

    inventory: Dict[str, Any] = {}
    for key, df in raw_dfs.items():
        null_counts = df.isna().sum().to_dict()
        inventory[key] = {
            "logical_name": RAW_FILE_NOTES[key]["logical_name"],
            "raw_filename": RAW_FILE_NOTES[key]["actual_file"],
            "note": RAW_FILE_NOTES[key]["note"],
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(df.columns),
            "missing_cells_total": int(df.isna().sum().sum()),
            "missing_by_column": {k: int(v) for k, v in null_counts.items() if v > 0},
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "has_coordinates": any(
                any(tok in c.lower() for tok in ("lat", "lon", "lng", "coord", "gps"))
                for c in df.columns
            ),
            "has_location_names": any(
                any(tok in c.lower() for tok in ("area", "ward", "zone", "station", "street", "location", "road"))
                for c in df.columns
            ),
            "has_sub_daily_time": any(
                any(tok in c.lower() for tok in ("hour", "time", "timestamp", "minute", "day_of_week"))
                for c in df.columns
            ),
        }
    return inventory


def validate_uploaded_geo_csv(df: pd.DataFrame, max_rows: int = 250_000) -> Dict[str, Any]:
    """Validate an optional user-uploaded CSV for geocoded hotspot clustering."""
    if df.empty:
        return {"valid": False, "error": "Uploaded CSV is empty."}
    if len(df) > max_rows:
        return {"valid": False, "error": f"Uploaded CSV exceeds safe row limit ({max_rows:,} rows)."}

    lower_map = {c.lower().strip(): c for c in df.columns}
    lat_col = next((lower_map[k] for k in ("latitude", "lat", "y") if k in lower_map), None)
    lon_col = next((lower_map[k] for k in ("longitude", "lon", "lng", "long", "x") if k in lower_map), None)
    if not lat_col or not lon_col:
        return {
            "valid": False,
            "error": "Could not find latitude/longitude columns. Expected names like 'latitude' and 'longitude' (or 'lat'/'lon').",
        }
    return {"valid": True, "lat_col": lat_col, "lon_col": lon_col, "rows": int(len(df))}
