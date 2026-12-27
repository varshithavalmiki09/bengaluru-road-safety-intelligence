# Phase 1 — Dataset Inspection & Feasibility Report

## 1. Raw Dataset Inventory

Four CSV files were discovered and preserved byte-for-byte in `data/raw/`. **Critical Audit Finding:** Two files have swapped filenames relative to their actual contents:

| Logical Dataset | Actual File in `data/raw/` | Rows × Cols | Coverage | Key Content |
| :--- | :--- | :---: | :--- | :--- |
| **Road Crashes** | `cases and fines collected.csv` *(swapped!)* | 19 × 5 | 2007–2025 | Annual fatal crashes, killed, non-fatal crashes, total |
| **Cases & Fines by Act** | `cases booked under MV act.csv` | 15 × 13 | 2011–2025 | M.V. Act, K.P. Act, Towing, K.T.C. Act, Automation, Totals |
| **Traffic Offences by Type** | `road crashes.csv` *(swapped!)* | 41 × 10 | 2018–2025 | 40 offence categories + Total row |
| **Drink & Drive Monthly** | `drunk and drive.csv` | 13 × 4 | 2016–2018 | Jan–Dec monthly counts (2018: Jan–Feb only) + Total row |

## 2. Data Quality Findings

1. **Quoted thousands commas** in Road Crashes (`"7,469"`, `"8,426"`). Handled explicitly during numeric conversion.
2. **Exact duplicates:** 0 across all four raw CSVs.
3. **Missing values preserved (not zero-filled):**
   - `cases booked under MV act.csv`: `K.T.C Act Cases` / `Fine` blank for **2011, 2012, 2019, 2020**.
   - `road crashes.csv` (offences): **13 missing cells in 2023**, **13 in 2025**, and `Carrying excess passenger in goods vehicles` absent in 2018–2020.
   - `drunk and drive.csv`: March–December 2018 recorded as `NA` (10 missing months).
4. **Arithmetic reconciliation discrepancies uncovered:**
   - Road Crashes: **0 mismatches** (`fatal + non_fatal == total` for all 19 years).
   - Cases & Fines (2022): sum of component acts = `10,466,432` vs reported `10,466,410` (**-22 case diff**).
   - Drink & Drive (2016): sum of Jan–Dec = `58,928` vs reported Total `59,028` (**+100 case diff**).
   - Cases & Fines vs Offences Table Totals (2018–2025): minor scope gap documented per year (e.g., 2018–2025 gaps between M.V. total and 40-offence sum).

## 3. Integration Feasibility

- **Supported join key:** Exact integer calendar `year` (`100%` deterministic match).
  - `integrated_annual_2011_2025.csv` (15 rows): Crashes + Enforcement Acts + Offence totals + D&D annual context.
  - `integrated_annual_2018_2025.csv` (8 rows): Enriched with 8 thematic offence categories and 10 key offences.
- **Unsupported join keys (absent in raw files):** Geographic area, ward, police station, traffic zone, latitude/longitude coordinates, day-of-week, hour-of-day, vehicle type, offender ID.

## 4. Module Feasibility Matrix

| Requested Module | Status | Scientific Approach |
| :--- | :--- | :--- |
| EDA & Temporal Analysis | **Fully Supported** | Annual 2007–2025 crashes, 2011–2025 enforcement, 2018–2025 offences, 2016–2018 monthly D&D |
| Geospatial Hotspot Pins | **Unsupported by raw CSVs** | No coordinates invented; built city context map + live Haversine DBSCAN uploader for future geocoded CSVs |
| Model A (Incident Severity) | **Adapted** | Incident-level unavailable; built leakage-free annual fatality-share direction classifier (LOOCV, N=17) |
| Model B (Spatial DBSCAN) | **Engine Ready** | Implemented & unit-tested Haversine DBSCAN + Bengaluru bbox validator |
| Model C (Violation Clustering) | **Fully Supported** | K-Means + PCA on 40 traffic offences (2018–2025) & 15 enforcement years (2011–2025) |
| Model D (Anomaly Detection) | **Fully Supported** | Isolation Forest + Robust MAD Z-Score on annual, offence-year, and monthly D&D data |
| Model E (Forecasting) | **Supported (with small-N caveat)** | Walk-forward expanding CV comparing 6 models with wide residual-based 95% intervals |
