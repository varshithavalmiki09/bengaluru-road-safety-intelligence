# Data Dictionary

## 1. `data/processed/crashes_annual_clean.csv` (19 rows, 2007–2025)
| Column | Type | Description |
| :--- | :--- | :--- |
| `year` | int | Calendar year (2007–2025) |
| `fatal_accidents` | int | Recorded fatal road crashes |
| `persons_killed` | int | Total fatalities recorded in fatal crashes |
| `non_fatal_accidents` | int | Recorded non-fatal road crashes |
| `total_accidents` | int | Reported total recorded crashes (`fatal + non_fatal`) |
| `fatality_share_pct` | float | `(fatal_accidents / total_accidents) * 100` |
| `killed_per_100_crashes` | float | `(persons_killed / total_accidents) * 100` |
| `killed_per_fatal_crash` | float | Average fatalities per fatal crash |
| `non_fatal_to_fatal_ratio` | float | Ratio of non-fatal to fatal crashes |
| `yoy_total_pct` / `yoy_fatal_pct` / `yoy_killed_pct` | float | Year-over-year percentage change |
| `is_covid_year` | bool | True for 2020 and 2021 |
| `outlier_total_iqr` / `outlier_fatal_iqr` | bool | IQR (1.5×) statistical outlier flags (rows retained) |
| `period` | str | Era grouping (`2007–2015`, `2016–2019`, `2020–2021 (COVID)`, `2022–2025 (Post-COVID)`) |

## 2. `data/processed/cases_fines_annual_clean.csv` (15 rows, 2011–2025)
| Column | Type | Description |
| :--- | :--- | :--- |
| `year` | int | Calendar year (2011–2025) |
| `mv_act_cases` / `mv_act_fine_inr` | float | Motor Vehicles Act cases booked & fines collected (INR) |
| `kp_act_cases` / `kp_act_fine_inr` | float | Karnataka Police Act cases & fines (INR) |
| `towing_cases` / `towing_charges_inr` | float | Towing cases & charges (INR); 0 from 2023–2025 |
| `ktc_act_cases` / `ktc_act_fine_inr` | float | Karnataka Traffic Control Act cases & fines (NaN when blank) |
| `automation_cases` / `automation_fine_inr` | float | ITMS / camera-automated cases & fines (INR) |
| `total_cases_booked` | float | Reported total traffic cases booked |
| `total_fine_collected_inr` | float | Reported total fines collected (INR) |
| `total_fine_crores_inr` | float | Fines expressed in INR Crores (`1e7`) |
| `ktc_reported` | bool | Explicit indicator distinguishing missing vs. reported K.T.C. Act |
| `automation_case_share_pct` | float | Share of total cases generated via automation (%) |
| `avg_fine_per_case_inr` | float | Average fine collected per booked case (INR) |
| `cases_reconciliation_diff` | float | `total_cases_booked - sum(component_cases)` |

## 3. `data/processed/offences_long_clean.csv` (320 rows, 40 offences × 8 years)
| Column | Type | Description |
| :--- | :--- | :--- |
| `sr_no` | int | Original serial index (1–40) |
| `offence_type` | str | Original offence label from source CSV |
| `offence_category` | str | Mapped thematic safety category (8 groups) |
| `year` | int | Calendar year (2018–2025) |
| `cases` | float | Recorded cases (`NaN` where blank in source) |
| `is_missing` | bool | True when blank/unreported in source CSV |
| `year_share_pct` | float | Offence's share of total recorded cases that year (%) |
| `year_rank` | float | Rank within year (1 = highest volume) |
| `yoy_change_pct` | float | Year-over-year % change (no forward-fill across gaps) |

## 4. `data/processed/drink_drive_monthly_clean.csv` (36 rows, 2016–2018)
| Column | Type | Description |
| :--- | :--- | :--- |
| `month` / `month_num` | str / int | Calendar month name and index (1–12) |
| `year` | int | 2016, 2017, or 2018 |
| `date` | date | ISO month-start date (`YYYY-MM-01`) |
| `cases` | float | Monthly Drink & Drive cases (`NaN` for Mar–Dec 2018) |
| `season` | str | Bengaluru climate season (`Winter`, `Summer`, `Monsoon`, `Post-Monsoon`) |
| `outlier_iqr` | bool | IQR (1.5×) outlier flag |

## 5. `data/processed/integrated_annual_2011_2025.csv` (15 rows)
Deterministic exact-`year` inner join of `crashes_annual_clean` and `cases_fines_annual_clean`, left-joined with annual offence totals and annual Drink & Drive completeness metadata.
