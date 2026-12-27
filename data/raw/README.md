# Raw Datasets (`data/raw/`)

These four small CSV files (~5.4 KB total) are **city-level aggregated public traffic statistics** sourced from Bengaluru Traffic Police (BTP) summary publications.

## File Inventory & Audit Note

| Original Filename (Preserved Verbatim) | Actual Logical Dataset | Rows | Coverage |
| :--- | :--- | :---: | :--- |
| `cases and fines collected.csv` | **Annual Road Crashes Summary** *(swapped filename)* | 19 | 2007–2025 |
| `cases booked under MV act.csv` | **Traffic Cases & Fines by Act** | 15 | 2011–2025 |
| `road crashes.csv` | **Traffic Offences by Type** *(swapped filename)* | 41 | 2018–2025 (40 offences + Total) |
| `drunk and drive.csv` | **Monthly Drink & Drive Cases** | 13 | 2016–2018 (2018 Jan–Feb only) |

## Redistributability & Privacy Check
- **Contains no personal data (PII), vehicle numbers, driver identities, GPS traces, or restricted police records.**
- All tables are aggregate annual or monthly city-wide summaries consistent with public Bengaluru Traffic Police (BTP) disclosures (`https://btp.gov.in/`).
- If your institutional policy restricts redistributing source CSVs directly, uncomment `data/raw/*.csv` in `.gitignore` and download them directly from BTP / Karnataka Open Data portals into this folder.

> **Important:** Original raw files are never edited in place. All cleaning happens in `src/preprocessing/cleaner.py`, outputting to `data/processed/`.
