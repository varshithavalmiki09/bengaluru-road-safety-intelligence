# External Datasets (`data/external/`)

Reserved for **optional future external datasets** (not included in this repository), such as:

- Geocoded Bengaluru crash or violation CSVs (`latitude`, `longitude`) for live Haversine DBSCAN hotspot detection via **Dashboard Page 4**.
- VAHAN vehicle registration counts, Bengaluru population, or road-network length tables needed to compute **exposure-normalized crash risk rates** (e.g., fatalities per 100,000 registered vehicles or per 100 million VKT).
- Official BBMP ward or Bengaluru Traffic Police station boundary GeoJSON files.

> Large or restricted external files (`*.csv`, `*.parquet`, `*.geojson`, `*.zip`) placed here are excluded automatically by `.gitignore`.
