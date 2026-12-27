# Deployment Guide

## Option 1: Streamlit Community Cloud (Recommended)

1. Push the repository to GitHub (excluding `.env`, `__pycache__/`, and virtual environments via `.gitignore`).
2. Ensure the processed artifacts (`data/processed/`, `models/`, `reports/`) are committed — or run the pipeline once during build — because the raw datasets are lightweight (~5 KB total) and processed outputs load instantaneously in Streamlit.
3. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repository, and set:
   - **Main file path:** `app.py`
   - **Python version:** `3.12`
4. `requirements.txt` contains all production dependencies with `numpy>=1.26,<2.0` compatibility pinned.
5. Verify health after deploy:
   - All 6 sidebar pages load cleanly.
   - Executive Report PDF download returns a valid PDF.
   - Geospatial tab renders Bengaluru reference map & uploader error-handles invalid CSVs gracefully.

## Option 2: FastAPI REST Service (Render / Railway / Fly.io)

Start command:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
```
Health check endpoint: `GET /health` (returns HTTP 200 and boolean artifact readiness flags).

## Security & Configuration Notes
- Never commit API keys or `.env` files.
- Uploaded CSVs on Page 4 are validated (`max_rows = 250,000`, required `lat`/`lon` columns) and processed purely in-memory without writing user uploads to disk.
- No local absolute paths are exposed in API responses or dashboard UI.
