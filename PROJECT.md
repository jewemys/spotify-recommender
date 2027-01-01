# Spotify Adaptive Playlist Recommender

## 1. Project Overview
An end-to-end machine learning recommendation web app that analyzes a user's Spotify playlist, discovers underlying musical "sub-vibes" via unsupervised clustering, recommends new tracks from a local catalog (`data/spotify_tracks.csv`), and adapts its recommendations in real time using user thumbs-up/thumbs-down feedback.

## 2. Core User Flows
1. **Input Modes (Dual Entry):**
   - **Spotify OAuth Login:** Connect Spotify account via OAuth to fetch user playlists and track lists.
   - **No-Login Fallback:** Paste a public Spotify playlist URL (parsed for track IDs/names and matched against `data/spotify_tracks.csv`) or select sample playlists from the local dataset.
2. **Sub-Vibe Clustering & Recommendation:**
   - Match retrieved playlist songs to standardized feature vectors in `data/spotify_tracks.csv`.
   - Cluster the playlist into distinct musical sub-vibes (e.g., K-Means) rather than averaging diverse genres together.
   - Retrieve top `K` candidate tracks per cluster using Cosine Similarity + Maximal Marginal Relevance (MMR) for artist diversity.
3. **One-Click Spotify Export:**
   - Authenticated users can push accepted recommendations directly into their Spotify playlist via the Spotify Web API (`playlist_add_items`).
4. **Adaptive Feedback Loop (Self-Improving Model):**
   - Users rate recommendations with **Thumbs Up** or **Thumbs Down**.
   - Feedback updates user session vectors using **Rocchio Relevance Feedback** and dynamically adjusts the exploration/diversity weight (`lambda`):
     - *Thumbs Up:* Pulls the active cluster vector closer to the liked song's features (exploitation).
     - *Thumbs Down:* Pushes the query vector away from the disliked song's features and boosts MMR diversity to explore new musical directions (exploration).
   - Persist feedback events in SQLite (`data/feedback.db`) for offline evaluation.

## 3. Non-Negotiable ML & Engineering Constraints
- **Feature Engineering (`src/pipeline.py`):** Use `StandardScaler` on continuous audio features (to handle tempo/loudness outliers), `OneHotEncoder` on categorical musical keys/modes, and weighted `TfidfVectorizer` on genre/artist tags. Save artifacts with `parquet` and `joblib`.
- **No Data Leakage:** Fit all scalers and encoders strictly on the catalog build step; never refit during inference. Always filter out tracks already present in the user's input playlist.
- **Backend (`app/main.py`):** FastAPI server loading precomputed vector artifacts at startup for <50ms inference.
- **Evaluation (`src/evaluate.py`):** Offline evaluation script measuring **NDCG@10** and **Artist Diversity** on held-out playlist tracks.
