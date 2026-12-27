"""Central configuration for the Bengaluru Road Safety & Traffic Intelligence System."""

from pathlib import Path
import os

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPORTS_DIR = REPORTS_DIR / "exports"
DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Ensure key runtime directories exist
for _dir in (PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR, MODELS_DIR, FIGURES_DIR, EXPORTS_DIR, DOCS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Raw dataset mapping.
# IMPORTANT: Two downloaded CSV files have swapped filenames relative to their actual contents.
# Original raw files in data/raw/ are preserved untouched for auditability and mapped by content here.
RAW_FILES = {
    "road_crashes": RAW_DATA_DIR / "cases and fines collected.csv",         # Actual content: Annual Road Crashes (2007-2025)
    "cases_and_fines": RAW_DATA_DIR / "cases booked under MV act.csv",      # Actual content: Cases & Fines by Act (2011-2025)
    "traffic_offences": RAW_DATA_DIR / "road crashes.csv",                  # Actual content: Cases by Type of Offences (2018-2025)
    "drink_and_drive": RAW_DATA_DIR / "drunk and drive.csv",                # Actual content: Monthly Drink & Drive (2016-2018)
}

RAW_FILE_NOTES = {
    "road_crashes": {
        "actual_file": "cases and fines collected.csv",
        "logical_name": "Annual Road Crashes Summary (2007–2025)",
        "note": "Filename is swapped with the offences table; preserved verbatim inside data/raw/.",
    },
    "cases_and_fines": {
        "actual_file": "cases booked under MV act.csv",
        "logical_name": "Annual Traffic Enforcement Cases & Fines by Act (2011–2025)",
        "note": "Aggregated city-level enforcement table under M.V., K.P., Towing, K.T.C. Acts, and Automation.",
    },
    "traffic_offences": {
        "actual_file": "road crashes.csv",
        "logical_name": "Annual Traffic Offences Breakdown by Category (2018–2025)",
        "note": "Filename is swapped with the road crashes table; preserved verbatim inside data/raw/.",
    },
    "drink_and_drive": {
        "actual_file": "drunk and drive.csv",
        "logical_name": "Monthly Drink & Drive Enforcement Cases (2016–2018)",
        "note": "2018 contains January–February only; March–December are recorded as NA.",
    },
}

# Processed dataset outputs
PROCESSED_FILES = {
    "crashes_clean": PROCESSED_DATA_DIR / "crashes_annual_clean.csv",
    "cases_fines_clean": PROCESSED_DATA_DIR / "cases_fines_annual_clean.csv",
    "offences_long_clean": PROCESSED_DATA_DIR / "offences_long_clean.csv",
    "offences_wide_clean": PROCESSED_DATA_DIR / "offences_wide_clean.csv",
    "drink_drive_monthly_clean": PROCESSED_DATA_DIR / "drink_drive_monthly_clean.csv",
    "drink_drive_annual_clean": PROCESSED_DATA_DIR / "drink_drive_annual_clean.csv",
    "integrated_annual": PROCESSED_DATA_DIR / "integrated_annual_2011_2025.csv",
    "integrated_2018_2025": PROCESSED_DATA_DIR / "integrated_annual_2018_2025.csv",
    "offence_profiles": PROCESSED_DATA_DIR / "offence_feature_profiles.csv",
    "data_quality_summary": PROCESSED_DATA_DIR / "data_quality_report.json",
    "integration_summary": PROCESSED_DATA_DIR / "integration_report.json",
}

# Bengaluru geographic reference constants (city centroid & plausible bounding box for validation only)
BENGALURU_CENTER = (12.9716, 77.5946)
BENGALURU_BBOX = {
    "lat_min": 12.75,
    "lat_max": 13.20,
    "lon_min": 77.40,
    "lon_max": 77.80,
}

# Modeling constants
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
COVID_YEARS = [2020, 2021]

# Visualization palette (smart-city analytics dark-slate / cyan / amber / coral theme)
THEME = {
    "primary": "#0F172A",       # Deep Slate Navy
    "secondary": "#1E293B",     # Card Slate
    "accent": "#0EA5E9",        # Smart-City Cyan Blue
    "accent_alt": "#14B8A6",    # Teal
    "warning": "#F59E0B",       # Amber
    "danger": "#EF4444",        # Coral Red (fatalities / alerts)
    "muted": "#64748B",         # Slate Gray
    "bg_light": "#F8FAFC",      # Clean Canvas
    "grid": "#E2E8F0",
    "palette": ["#0EA5E9", "#EF4444", "#14B8A6", "#F59E0B", "#6366F1", "#EC4899", "#22C55E", "#8B5CF6"],
}

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
