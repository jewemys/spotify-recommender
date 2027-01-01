# Spotify Aero Adaptive Playlist Recommender

An end-to-end machine learning recommendation app featuring pure-NumPy K-Means++ sub-vibe clustering, cosine similarity retrieval with artist diversity, cross-genre serendipity discovery, real-time Rocchio relevance feedback (persisted in SQLite), and an authentic Windows 7 / Vista Frutiger Aero UI.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Build Feature Artifacts (Phase 1)

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

## Run as a Native Desktop App

```powershell
.\.venv\Scripts\python.exe desktop.py
```

This starts the FastAPI server on a free local port in a background daemon thread and opens a native `pywebview` window (`1100×780`).

## Run as a Web / Mobile LAN Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Desktop browser: `http://localhost:8000`
- Mobile device on the same Wi-Fi network: `http://<your-computer-lan-ip>:8000`

## Optional: Enable Spotify OAuth & One-Click Export

Create a `.env` file in the project root with your Spotify Developer credentials:

```env
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
# Optional override; otherwise computed dynamically from the request host
# SPOTIFY_REDIRECT_URI=http://localhost:8000/auth/callback
```

If `SPOTIFY_CLIENT_ID` is not set, Spotify OAuth buttons are gracefully disabled with a tooltip while **Sample Playlists** and **Public Playlist URL** remain 100% functional.

## Tests & Offline Benchmark

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.evaluate
```
