# Spotify Aero Adaptive Playlist Recommender

An end-to-end machine learning recommendation system that analyzes a Spotify playlist, discovers underlying musical sub-vibes using a **pure-NumPy K-Means++** implementation, retrieves diverse candidates with **vectorized cosine similarity** and a **cross-genre serendipity slot**, and adapts in real time using **Rocchio relevance feedback** persisted in SQLite. Served through a **FastAPI** backend, a responsive **Windows 7 / Vista Aero** web interface, and a native **pywebview** desktop wrapper.

---

## System Architecture

```text
data/spotify_tracks.csv (114,000 raw tracks)
          |
          v
+-------------------------------------------------------------------+
| src/pipeline.py                                                   |
|  - Drop missing IDs / >2 missing audio features                   |
|  - Deduplicate on (clean_title, clean_artist), keep max popularity|
|  - Aggregate unique track_genre tags into metadata                |
|  - Leak-free ColumnTransformer (StandardScaler + OneHotEncoder)   |
+-------------------------------------------------------------------+
          |
          +--> artifacts/track_vectors.parquet (81,206 x 142 float32)
          +--> artifacts/tracks_meta.parquet
          +--> artifacts/feature_pipeline.joblib
          |
          v
+-------------------------------------------------------------------+
| src/recommender.py                                                |
|  - CustomKMeans (pure NumPy, K-Means++ init, no sklearn.cluster)  |
|  - Automated Elbow selection (relative inertia drop < 15%)        |
|  - Vectorized cosine similarity & proportional slot allocation    |
|  - Max 1 track per artist + cross-genre Serendipity (0.40 - 0.65) |
+-------------------------------------------------------------------+
          |
          v
+-------------------------------------------------------------------+
| src/feedback.py  <--->  data/feedback.db (SQLite)                 |
|  - Persist (+1 / -1) ratings per session & cluster                |
|  - Rocchio centroid updates (alpha=0.25, beta=0.30)               |
|  - Exclude disliked tracks; boost discovery slots (1 -> 2)        |
+-------------------------------------------------------------------+
          |
          v
+-------------------------------------------------------------------+
| app/main.py (FastAPI, artifacts loaded once at startup lifespan)  |
|  - /api/recommend/from-tracks   /api/recommend/from-url           |
|  - /api/sample-playlists        /api/feedback                     |
|  - /auth/login, /auth/callback, /api/me/playlists, .../add        |
+-------------------------------------------------------------------+
          |
          +--> app/static/ (responsive Windows 7 / Vista Aero UI)
          +--> desktop.py  (native pywebview window on 127.0.0.1:8000)
```

---

## Technical Highlights

- **From-Scratch NumPy K-Means++ (`src/recommender.py`):** Implemented `CustomKMeans` purely in NumPy with D-squared weighted K-Means++ initialization, vectorized Euclidean distance assignment, empty-cluster reassignment, and convergence tolerance (`tol=1e-4`, `max_iter=100`). An automated Elbow method tests `k = 1 .. min(5, max(1, len(tracks) // 3))` and selects the optimal `k` once the relative inertia drop falls below 15%.
- **Cross-Genre Serendipity Slot:** Reserves 1 of 10 recommendation slots for a track whose genres do not overlap the input playlist and whose cosine similarity to the primary cluster falls within the moderate band (`0.40 <= similarity <= 0.65`), ranked by track popularity to keep discovery fresh without being random.
- **Online Rocchio Relevance Feedback (`src/feedback.py`):** Stores session-level thumbs-up (`+1`) and thumbs-down (`-1`) events in SQLite (`data/feedback.db`) with context-managed connection cleanup. Likes pull the target cluster centroid toward the liked vector (`c = c + 0.25 * (v - c)`); dislikes push it away (`c = c - 0.30 * (v - c)`), exclude the track from future recommendations in that session, and automatically increase the serendipity quota from 1 slot to 2 slots after 2+ dislikes.
- **Leak-Free Feature Pipeline (`src/pipeline.py`):** Fits a `sklearn.compose.ColumnTransformer` strictly on the deduplicated catalog build step (`81,206` unique tracks, `142` `float32` features, 0 NaNs):
  - Continuous audio (10 features): median `SimpleImputer` + `StandardScaler` (mean 0, std 1).
  - Binary (`explicit`, `mode`): cast strictly to `0`/`1` integers (unstandardized).
  - Categorical musical (`key`, `time_signature`): `OneHotEncoder(handle_unknown="ignore")`.
  - Genre (`track_genre`): `OneHotEncoder` weighted by `0.3` so genre informs similarity without overpowering audio features.
  - Serialized to `artifacts/track_vectors.parquet`, `artifacts/tracks_meta.parquet`, and `artifacts/feature_pipeline.joblib` using top-level picklable functions.

---

## Offline Evaluation Benchmark

Evaluated in `src/evaluate.py` across **50 cohesive multi-genre test playlists** (`18–24` tracks each, 2–3 distinct seed sub-vibes) using a strictly leak-free **80/20 split** and an industry-standard **1-in-100 candidate ranking pool** (masked ground-truth tracks mixed with random negative distractors disjoint from the playlist):

| Model | Recall@10 | NDCG@10 | Artist Diversity@10 |
| :--- | :---: | :---: | :---: |
| Naive Single-Centroid Baseline (`k=1`) | 0.4840 | 0.4243 | 0.9940 |
| Sub-Vibe K-Means++ + Diversity | **0.8020** (+0.3180) | **0.6207** (+0.1964) | **1.0000** (+0.0060) |

Sub-vibe clustering outperforms the single-centroid baseline by **+31.8% absolute Recall@10** (+65.7% relative), **+19.6% absolute NDCG@10** (+46.3% relative), and achieves **1.0000 Artist Diversity@10**.

---

## Known Limitations & Engineering Trade-offs

- **Spotify OAuth & Developer Tier Restrictions:** Full Spotify OAuth login (`spotipy`) and playlist export endpoints (`/auth/login`, `/auth/callback`, `/api/me/playlists`, `/api/playlists/{playlist_id}/add`) are implemented and functional in the backend, but live multi-user account connection is disabled in the public demo due to Spotify Web API developer/Premium tier restrictions on the host account. Users can test the full pipeline via **Public Playlist URLs** or the built-in curated **Sample Playlists**.
- **Catalog Coverage & Small-Sample Fallback (`k=1` Degeneration):** Because the static local dataset (`data/spotify_tracks.csv`) contains a finite catalog rather than Spotify's full 100M+ track library, niche or newly released playlists may only partially match a handful of tracks in the local catalog. When very few tracks match (`< 6` songs), the automated Elbow Method intentionally collapses to `k = 1` (single-centroid averaging), which can pull recommendations in a single narrow direction and produce more naive, less nuanced matches compared to richly matched playlists.

---

## Repository Structure

```text
spotify-ml/
├── app/
│   ├── main.py                 # FastAPI server, inference engine, OAuth & URL parsing
│   └── static/
│       ├── index.html          # Windows 7 / Vista Aero UI markup
│       ├── styles.css          # Sharp-edged Aero glass stylesheet (mobile-responsive)
│       └── app.js              # Frontend state, feedback loop & export modal
├── src/
│   ├── pipeline.py             # Phase 1: cleaning, dedup & ColumnTransformer artifact build
│   ├── recommender.py          # Phase 2: pure-NumPy CustomKMeans, cosine sim & Serendipity
│   ├── feedback.py             # Phase 3: SQLite FeedbackStore & Rocchio centroid updates
│   └── evaluate.py             # Offline 1-in-100 candidate ranking benchmark
├── tests/
│   ├── test_pipeline.py        # Pipeline cleaning, dedup & artifact tests
│   ├── test_recommender.py     # Pure-NumPy K-Means, similarity & serendipity tests
│   └── test_feedback.py        # SQLite persistence, Rocchio math & metric tests
├── desktop.py                  # Native pywebview desktop wrapper (127.0.0.1:8000)
├── requirements.txt            # Python dependencies
├── PROJECT.md                  # Architecture & ML constraints spec
└── README.md
```

---

## Quickstart

### 1. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Build Feature Artifacts

Place `spotify_tracks.csv` in `data/` and run:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

### 3. Run Tests & Offline Benchmark

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.evaluate
```

### 4. Launch as a Native Desktop App

```powershell
.\.venv\Scripts\python.exe desktop.py
```

### 5. Launch as a Web / Mobile LAN Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Desktop browser: `http://127.0.0.1:8000`
- Mobile device on the same network: `http://<your-computer-lan-ip>:8000`

### Optional: Spotify OAuth Configuration

Create a `.env` file in the project root:

```env
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8000/auth/callback
```

If `SPOTIFY_CLIENT_ID` is not set, OAuth controls are gracefully disabled while **Sample Playlists** and **Public Playlist URL** remain fully functional.
