"""Phase 4: FastAPI backend for the Spotify Aero Adaptive Playlist Recommender."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
except ImportError:  # pragma: no cover - optional fallback
    spotipy = None
    SpotifyOAuth = None

from src.feedback import (
    BASE_SERENDIPITY_SLOTS,
    BOOSTED_SERENDIPITY_SLOTS,
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_DB_PATH,
    DISLIKE_BOOST_THRESHOLD,
    FeedbackStore,
    apply_rocchio_feedback,
)
from src.recommender import (
    DEFAULT_META_PATH,
    DEFAULT_VECTORS_PATH,
    SERENDIPITY_MAX_SIM,
    SERENDIPITY_MIN_SIM,
    SpotifyRecommender,
    _allocate_slots,
    _parse_genres,
    build_cluster_label,
    select_optimal_kmeans,
)

STATIC_DIR = Path(__file__).parent / "static"
SPOTIFY_SCOPES = "playlist-read-private playlist-read-collaborative playlist-modify-public playlist-modify-private"
PLAYLIST_ID_RE = re.compile(r"(?:playlist/|playlist:)([A-Za-z0-9]{22})")
NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.DOTALL)


# ---------------------------------------------------------------------------
# Pydantic request models
# ---------------------------------------------------------------------------
class TitleArtistPair(BaseModel):
    title: str
    artist: str


class RecommendFromTracksRequest(BaseModel):
    track_ids: list[str] = Field(default_factory=list)
    tracks: list[TitleArtistPair] = Field(default_factory=list)
    session_id: str | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    serendipity_slots: int = Field(default=BASE_SERENDIPITY_SLOTS, ge=0, le=5)


class RecommendFromUrlRequest(BaseModel):
    url: str
    session_id: str | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    serendipity_slots: int = Field(default=BASE_SERENDIPITY_SLOTS, ge=0, le=5)


class FeedbackRequest(BaseModel):
    session_id: str
    track_id: str
    cluster_id: int = 0
    rating: int
    playlist_track_ids: list[str] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    serendipity_slots: int = Field(default=BASE_SERENDIPITY_SLOTS, ge=0, le=5)


class AddToPlaylistRequest(BaseModel):
    track_id: str


# ---------------------------------------------------------------------------
# Sample playlists builder
# ---------------------------------------------------------------------------
def _build_sample_playlists(meta_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Create 4 curated multi-genre sample playlists from tracks_meta.parquet."""
    specs = [
        {
            "id": "sample_chill_mix",
            "name": "Morning Mist & Acoustic",
            "description": "Warm acoustic guitar, mellow indie, and soft piano for slow mornings.",
            "recipes": [("acoustic", 4), ("indie", 4), ("piano", 4)],
        },
        {
            "id": "sample_aero_pulse",
            "name": "Frutiger Pulse: EDM & House",
            "description": "High-energy dance, progressive house, and sunlit electronic anthems.",
            "recipes": [("edm", 4), ("house", 4), ("electro", 4)],
        },
        {
            "id": "sample_study_focus",
            "name": "Glass Focus: Classical & Ambient",
            "description": "Instrumental classical, ambient textures, and calm new-age instrumentals.",
            "recipes": [("classical", 4), ("ambient", 4), ("new-age", 4)],
        },
        {
            "id": "sample_genre_clash",
            "name": "Skyline Shuffle: Mixed Vibes",
            "description": "A bold blend of rock, hip-hop, and acoustic tracks to showcase sub-vibe clustering.",
            "recipes": [("rock", 4), ("hip-hop", 4), ("acoustic", 4)],
        },
    ]

    curated: list[dict[str, Any]] = []
    for spec in specs:
        picked_rows: list[pd.Series] = []
        used_ids: set[str] = set()
        used_artists: set[str] = set()

        for genre, count in spec["recipes"]:
            mask = (
                meta_df["track_genre"]
                .astype(str)
                .str.lower()
                .apply(lambda g: genre in _parse_genres(g))
                & (~meta_df["track_id"].isin(used_ids))
            )
            subset = meta_df[mask].sort_values("popularity", ascending=False)
            added = 0
            for _, row in subset.iterrows():
                artist_key = str(row["clean_artist"]).strip().lower()
                if artist_key in used_artists:
                    continue
                picked_rows.append(row)
                used_ids.add(str(row["track_id"]))
                used_artists.add(artist_key)
                added += 1
                if added >= count:
                    break

        curated.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "description": spec["description"],
                "genres": [g for g, _ in spec["recipes"]],
                "track_count": len(picked_rows),
                "track_ids": [str(r["track_id"]) for r in picked_rows],
                "preview_tracks": [
                    {
                        "track_id": str(r["track_id"]),
                        "track_name": str(r["track_name"]),
                        "artists": str(r["artists"]),
                        "track_genre": str(r["track_genre"]),
                    }
                    for r in picked_rows[:6]
                ],
            }
        )
    return curated


# ---------------------------------------------------------------------------
# OAuth helpers
# ---------------------------------------------------------------------------
def _oauth_configured() -> bool:
    return bool(
        spotipy is not None
        and os.getenv("SPOTIFY_CLIENT_ID", "").strip()
        and os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
    )


def _get_redirect_uri() -> str:
    configured = os.getenv("SPOTIFY_REDIRECT_URI", "").strip()
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="SPOTIFY_REDIRECT_URI is not set in .env.",
        )
    return configured


def _build_oauth() -> SpotifyOAuth:
    return SpotifyOAuth(
        client_id=os.environ["SPOTIFY_CLIENT_ID"].strip(),
        client_secret=os.environ["SPOTIFY_CLIENT_SECRET"].strip(),
        redirect_uri=_get_redirect_uri(),
        scope=SPOTIFY_SCOPES,
        cache_path=None,
        show_dialog=False,
    )


def _get_or_create_session_id(request: Request, explicit_sid: str | None = None) -> str:
    if explicit_sid and explicit_sid.strip():
        return explicit_sid.strip()
    cookie_sid = request.cookies.get("aero_sid")
    if cookie_sid and cookie_sid.strip():
        return cookie_sid.strip()
    return f"aero_{secrets.token_urlsafe(12)}"


# ---------------------------------------------------------------------------
# Public Spotify playlist URL parsing
# ---------------------------------------------------------------------------
def _extract_playlist_id(url: str) -> str | None:
    match = PLAYLIST_ID_RE.search(url.strip())
    return match.group(1) if match else None


def _fetch_public_playlist_tracks(playlist_id: str) -> list[dict[str, str]]:
    """Extract track metadata from a public Spotify playlist.

    Uses Spotipy client credentials if configured, otherwise parses Spotify's
    public embed page (`__NEXT_DATA__` JSON).
    """
    tracks: list[dict[str, str]] = []

    if _oauth_configured():
        try:
            from spotipy.oauth2 import SpotifyClientCredentials

            auth = SpotifyClientCredentials(
                client_id=os.environ["SPOTIFY_CLIENT_ID"].strip(),
                client_secret=os.environ["SPOTIFY_CLIENT_SECRET"].strip(),
            )
            sp = spotipy.Spotify(auth_manager=auth)
            results = sp.playlist_items(playlist_id, limit=100)
            for item in results.get("items", []):
                tr = item.get("track")
                if not tr or not tr.get("id"):
                    continue
                artists = ";".join(a["name"] for a in tr.get("artists", []) if a.get("name"))
                tracks.append(
                    {
                        "track_id": str(tr["id"]),
                        "title": str(tr.get("name", "")),
                        "artist": artists,
                    }
                )
            if tracks:
                return tracks
        except Exception:
            pass

    # Fallback: parse public Spotify embed page
    embed_url = f"https://open.spotify.com/embed/playlist/{playlist_id}"
    req = urllib.request.Request(
        embed_url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SpotifyAero/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch public playlist from Spotify: {exc}",
        ) from exc

    m = NEXT_DATA_RE.search(html)
    if not m:
        raise HTTPException(
            status_code=404,
            detail="Could not parse tracks from this Spotify playlist URL. Make sure it is public.",
        )

    try:
        payload = json.loads(m.group(1))
        track_list = (
            payload.get("props", {})
            .get("pageProps", {})
            .get("state", {})
            .get("data", {})
            .get("entity", {})
            .get("trackList", [])
        )
        for item in track_list:
            uri = str(item.get("uri", ""))
            tid = uri.split(":")[-1] if uri.startswith("spotify:track:") else ""
            title = str(item.get("title", ""))
            artist = str(item.get("subtitle", "")).replace(", ", ";")
            if tid or (title and artist):
                tracks.append({"track_id": tid, "title": title, "artist": artist})
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to decode playlist data: {exc}",
        ) from exc

    return tracks


# ---------------------------------------------------------------------------
# Core inference engine (loads once, <50ms per request)
# ---------------------------------------------------------------------------
def _compute_recommendations_payload(
    app_state: Any,
    session_id: str,
    playlist_track_ids: list[str],
    top_k: int = 10,
    requested_serendipity_slots: int = BASE_SERENDIPITY_SLOTS,
    unmatched_count: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    recommender: SpotifyRecommender = app_state.recommender
    feedback_store: FeedbackStore = app_state.feedback_store

    playlist_indices = recommender._resolve_playlist_indices(playlist_track_ids)
    if not playlist_indices:
        raise HTTPException(
            status_code=404,
            detail="No matching tracks were found in the local catalog.",
        )

    # Cache session playlist for fast feedback re-ranking
    app_state.session_playlists[session_id] = [recommender._track_ids[i] for i in playlist_indices]

    playlist_vecs = recommender.vectors[playlist_indices]
    kmeans, inertia_curve = select_optimal_kmeans(playlist_vecs, random_state=42)
    assert kmeans.centroids_ is not None and kmeans.labels_ is not None

    # Load session feedback and apply Rocchio updates
    feedback_events = feedback_store.get_session_feedback(session_id)
    track_vec_map: dict[str, np.ndarray] = {}
    for ev in feedback_events:
        tid = str(ev["track_id"])
        idx = recommender._id_to_idx.get(tid)
        if idx is not None:
            track_vec_map[tid] = recommender.vectors[idx]

    rocchio = apply_rocchio_feedback(
        centroids=kmeans.centroids_,
        feedback_events=feedback_events,
        track_vectors=track_vec_map,
        alpha=DEFAULT_ALPHA,
        beta=DEFAULT_BETA,
    )

    # Effective serendipity quota: boost to 2 after >= 2 thumbs-down events
    effective_serendipity = max(requested_serendipity_slots, rocchio.serendipity_slots)
    if rocchio.n_dislikes >= DISLIKE_BOOST_THRESHOLD:
        effective_serendipity = max(effective_serendipity, BOOSTED_SERENDIPITY_SLOTS)
    n_serendipity = min(effective_serendipity, max(0, top_k - 1))
    n_regular = top_k - n_serendipity

    excluded_ids: set[str] = {recommender._track_ids[i] for i in playlist_indices} | rocchio.excluded_track_ids
    excluded_title_artist: set[tuple[str, str]] = {
        recommender._title_artist_keys[i] for i in playlist_indices
    }
    input_genres: set[str] = set()
    for i in playlist_indices:
        input_genres.update(recommender._genre_sets[i])

    labels = kmeans.labels_
    cluster_sizes = {int(cid): int(np.sum(labels == cid)) for cid in range(kmeans.n_clusters)}
    primary_cluster_id = max(cluster_sizes.keys(), key=lambda c: (cluster_sizes[c], -c))
    slot_allocation = _allocate_slots(cluster_sizes, n_regular)

    # Build sub-vibe cluster summaries with human-readable labels
    clusters_summary: list[dict[str, Any]] = []
    cluster_labels_map: dict[int, str] = {}
    audio_col_indices: dict[str, int] = {
        col: i for i, col in enumerate(app_state.feature_names) if col.startswith("audio__")
    }
    total_tracks = len(playlist_indices)
    for cid in sorted(cluster_sizes.keys(), key=lambda c: (-cluster_sizes[c], c)):
        member_indices = [playlist_indices[pos] for pos, lbl in enumerate(labels) if int(lbl) == cid]
        member_genre_sets = [recommender._genre_sets[mi] for mi in member_indices]
        audio_means = (
            {
                col: float(recommender.vectors[member_indices, idx].mean())
                for col, idx in audio_col_indices.items()
            }
            if member_indices
            else None
        )
        vibe_label, top_genres = build_cluster_label(cid, member_genre_sets, audio_means)
        cluster_labels_map[int(cid)] = vibe_label
        clusters_summary.append(
            {
                "cluster_id": int(cid),
                "size": int(cluster_sizes[cid]),
                "share": round(cluster_sizes[cid] / float(total_tracks), 4),
                "vibe_label": vibe_label,
                "top_genres": top_genres,
                "is_primary": cid == primary_cluster_id,
            }
        )

    # Vectorized cosine similarity using pre-normalized matrix for <50ms inference
    centroid_norms = np.maximum(np.linalg.norm(rocchio.updated_centroids, axis=1, keepdims=True), 1e-12)
    unit_centroids = rocchio.updated_centroids / centroid_norms
    sim_matrix = unit_centroids @ app_state.unit_vectors.T

    chosen_indices: set[int] = set()
    used_artists: set[str] = set()

    def _is_eligible(idx: int) -> bool:
        if idx in chosen_indices:
            return False
        if recommender._track_ids[idx] in excluded_ids:
            return False
        if recommender._title_artist_keys[idx] in excluded_title_artist:
            return False
        cand_artists = recommender._artist_sets[idx]
        if cand_artists and not cand_artists.isdisjoint(used_artists):
            return False
        return True

    def _make_record(idx: int, cid: int, score: float, is_serendipity: bool) -> dict[str, Any]:
        row = recommender.meta_df.iloc[idx]
        return {
            "track_id": recommender._track_ids[idx],
            "track_name": str(row["track_name"]),
            "artists": str(row["artists"]),
            "album_name": str(row["album_name"]),
            "popularity": int(row["popularity"]),
            "track_genre": str(row["track_genre"]),
            "similarity_score": round(float(score), 4),
            "cluster_id": int(cid),
            "cluster_label": cluster_labels_map.get(int(cid), f"Cluster {int(cid) + 1}"),
            "is_serendipity": bool(is_serendipity),
        }

    sorted_orders = {cid: np.argsort(-sim_matrix[cid]) for cid in range(kmeans.n_clusters)}
    recs: list[dict[str, Any]] = []

    def _pick_from_cluster(cid: int, needed: int) -> list[dict[str, Any]]:
        picks: list[dict[str, Any]] = []
        sims = sim_matrix[cid]
        for idx in sorted_orders[cid]:
            i = int(idx)
            if not _is_eligible(i):
                continue
            chosen_indices.add(i)
            used_artists.update(recommender._artist_sets[i])
            picks.append(_make_record(i, cid, float(sims[i]), is_serendipity=False))
            if len(picks) >= needed:
                break
        return picks

    for cid in sorted(cluster_sizes.keys(), key=lambda c: (-cluster_sizes[c], c)):
        if slot_allocation[cid] > 0:
            recs.extend(_pick_from_cluster(cid, slot_allocation[cid]))

    # Cross-genre serendipity discovery picks (vectorized band prefilter for speed)
    if n_serendipity > 0:
        primary_sims = sim_matrix[primary_cluster_id]
        midpoint = 0.5 * (SERENDIPITY_MIN_SIM + SERENDIPITY_MAX_SIM)
        band_idxs = np.flatnonzero(
            (primary_sims >= SERENDIPITY_MIN_SIM) & (primary_sims <= SERENDIPITY_MAX_SIM)
        )
        in_band_candidates = [
            int(i)
            for i in band_idxs
            if recommender._genre_sets[int(i)].isdisjoint(input_genres) and _is_eligible(int(i))
        ]
        in_band_candidates.sort(
            key=lambda i: (
                recommender._popularities[i],
                -abs(float(primary_sims[i]) - midpoint),
            ),
            reverse=True,
        )

        added = 0
        for i in in_band_candidates:
            if not _is_eligible(i):
                continue
            chosen_indices.add(i)
            used_artists.update(recommender._artist_sets[i])
            recs.append(_make_record(i, primary_cluster_id, float(primary_sims[i]), is_serendipity=True))
            added += 1
            if added >= n_serendipity:
                break

        # Graceful fallback if similarity band lacked enough cross-genre tracks
        if added < n_serendipity:
            closest_order = np.argsort(np.abs(primary_sims - midpoint))
            for idx in closest_order:
                i = int(idx)
                if not recommender._genre_sets[i].isdisjoint(input_genres):
                    continue
                if not _is_eligible(i):
                    continue
                chosen_indices.add(i)
                used_artists.update(recommender._artist_sets[i])
                recs.append(_make_record(i, primary_cluster_id, float(primary_sims[i]), is_serendipity=True))
                added += 1
                if added >= n_serendipity:
                    break

    if len(recs) < top_k:
        recs.extend(_pick_from_cluster(primary_cluster_id, top_k - len(recs)))

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "session_id": session_id,
        "matched_count": len(playlist_indices),
        "unmatched_count": unmatched_count,
        "optimal_k": int(kmeans.n_clusters),
        "inertia_curve": inertia_curve,
        "clusters": clusters_summary,
        "serendipity_slots": n_serendipity,
        "feedback_summary": {
            "n_likes": rocchio.n_likes,
            "n_dislikes": rocchio.n_dislikes,
            "disliked_track_ids": sorted(rocchio.excluded_track_ids),
            "serendipity_boosted": rocchio.n_dislikes >= DISLIKE_BOOST_THRESHOLD,
        },
        "recommendations": recs,
        "inference_ms": inference_ms,
    }


# ---------------------------------------------------------------------------
# FastAPI lifespan & app factory
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    recommender = SpotifyRecommender.from_artifacts(DEFAULT_VECTORS_PATH, DEFAULT_META_PATH)
    feature_names = list(pd.read_parquet(DEFAULT_VECTORS_PATH).columns)
    norms = np.maximum(np.linalg.norm(recommender.vectors, axis=1, keepdims=True), 1e-12)
    app.state.recommender = recommender
    app.state.feature_names = feature_names
    app.state.unit_vectors = (recommender.vectors / norms).astype(np.float64)
    app.state.title_artist_to_id = {
        key: tid for key, tid in zip(recommender._title_artist_keys, recommender._track_ids)
    }
    app.state.feedback_store = FeedbackStore(DEFAULT_DB_PATH)
    app.state.sample_playlists = _build_sample_playlists(recommender.meta_df)
    app.state.session_playlists = {}
    app.state.session_tokens = {}
    client_id_loaded = bool(os.getenv("SPOTIFY_CLIENT_ID", "").strip())
    client_secret_loaded = bool(os.getenv("SPOTIFY_CLIENT_SECRET", "").strip())
    redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "").strip()
    if client_id_loaded and client_secret_loaded and spotipy is not None:
        print("[Startup] Spotify OAuth: SPOTIFY_CLIENT_ID loaded (enabled).")
    elif client_id_loaded and not client_secret_loaded:
        print("[Startup] Spotify OAuth: SPOTIFY_CLIENT_ID loaded, but SPOTIFY_CLIENT_SECRET is missing (disabled).")
    else:
        print("[Startup] Spotify OAuth: SPOTIFY_CLIENT_ID not found in .env (guest mode).")
    print(f"[Startup] Spotify redirect_uri: {redirect_uri!r}")
    yield


app = FastAPI(title="Spotify Aero Adaptive Recommender", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return clean JSON instead of raw tracebacks for unexpected API errors."""
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
    return JSONResponse(status_code=500, content={"detail": "Unexpected application error."})

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check(request: Request) -> dict[str, Any]:
    rec: SpotifyRecommender = request.app.state.recommender
    return {
        "status": "ok",
        "catalog_size": len(rec._track_ids),
        "feature_dim": int(rec.vectors.shape[1]),
    }


@app.get("/api/config")
def get_config(request: Request) -> dict[str, Any]:
    sid = request.cookies.get("aero_sid", "")
    oauth_ok = _oauth_configured()
    authenticated = bool(oauth_ok and sid and sid in request.app.state.session_tokens)
    return {
        "oauth_enabled": oauth_ok,
        "oauth_authenticated": authenticated,
        "oauth_disabled_reason": (
            None
            if oauth_ok
            else "Spotify OAuth is disabled (set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in .env to enable)."
        ),
    }


@app.get("/api/sample-playlists")
def get_sample_playlists(request: Request) -> dict[str, Any]:
    return {"playlists": request.app.state.sample_playlists}


@app.post("/api/recommend/from-tracks")
def recommend_from_tracks(
    body: RecommendFromTracksRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    sid = _get_or_create_session_id(request, body.session_id)
    response.set_cookie("aero_sid", sid, httponly=True, samesite="lax")

    resolved_ids: list[str] = list(body.track_ids)
    unmatched = 0
    ta_map: dict[tuple[str, str], str] = request.app.state.title_artist_to_id
    for pair in body.tracks:
        key = (pair.title.strip().lower(), pair.artist.strip().lower())
        tid = ta_map.get(key)
        if tid:
            resolved_ids.append(tid)
        else:
            unmatched += 1

    if not resolved_ids:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one valid track_id or matching title + artist pair.",
        )

    return _compute_recommendations_payload(
        app_state=request.app.state,
        session_id=sid,
        playlist_track_ids=resolved_ids,
        top_k=body.top_k,
        requested_serendipity_slots=body.serendipity_slots,
        unmatched_count=unmatched,
    )


@app.post("/api/recommend/from-url")
def recommend_from_url(
    body: RecommendFromUrlRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    sid = _get_or_create_session_id(request, body.session_id)
    response.set_cookie("aero_sid", sid, httponly=True, samesite="lax")

    playlist_id = _extract_playlist_id(body.url)
    if not playlist_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid Spotify playlist URL. Paste a link like https://open.spotify.com/playlist/...",
        )

    extracted = _fetch_public_playlist_tracks(playlist_id)
    rec: SpotifyRecommender = request.app.state.recommender
    ta_map: dict[tuple[str, str], str] = request.app.state.title_artist_to_id

    matched_ids: list[str] = []
    seen_ids: set[str] = set()
    unmatched = 0
    for item in extracted:
        tid = item.get("track_id", "")
        matched_tid: str | None = None
        if tid and tid in rec._id_to_idx:
            matched_tid = tid
        else:
            key = (item.get("title", "").strip().lower(), item.get("artist", "").strip().lower())
            if key in ta_map:
                matched_tid = ta_map[key]

        if matched_tid and matched_tid not in seen_ids:
            matched_ids.append(matched_tid)
            seen_ids.add(matched_tid)
        elif not matched_tid:
            unmatched += 1

    if not matched_ids:
        raise HTTPException(
            status_code=404,
            detail="Fetched playlist, but none of its tracks matched the local catalog.",
        )

    payload = _compute_recommendations_payload(
        app_state=request.app.state,
        session_id=sid,
        playlist_track_ids=matched_ids,
        top_k=body.top_k,
        requested_serendipity_slots=body.serendipity_slots,
        unmatched_count=unmatched,
    )
    payload["source_playlist_id"] = playlist_id
    return payload


@app.post("/api/feedback")
def submit_feedback(
    body: FeedbackRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    if body.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating must be +1 or -1.")

    sid = _get_or_create_session_id(request, body.session_id)
    response.set_cookie("aero_sid", sid, httponly=True, samesite="lax")

    feedback_store: FeedbackStore = request.app.state.feedback_store
    feedback_store.record_feedback(
        session_id=sid,
        track_id=body.track_id,
        cluster_id=body.cluster_id,
        rating=body.rating,
    )

    playlist_ids = body.playlist_track_ids or request.app.state.session_playlists.get(sid)
    if not playlist_ids:
        raise HTTPException(
            status_code=400,
            detail="No active playlist found for this session. Load a playlist first.",
        )

    payload = _compute_recommendations_payload(
        app_state=request.app.state,
        session_id=sid,
        playlist_track_ids=playlist_ids,
        top_k=body.top_k,
        requested_serendipity_slots=body.serendipity_slots,
    )
    payload["last_feedback"] = {
        "track_id": body.track_id,
        "cluster_id": body.cluster_id,
        "rating": body.rating,
    }
    return payload


# ---------------------------------------------------------------------------
# Spotify OAuth & Export routes
# ---------------------------------------------------------------------------
@app.get("/auth/login")
def auth_login(request: Request) -> Response:
    if not _oauth_configured():
        return JSONResponse(
            status_code=503,
            content={"detail": "Spotify OAuth is not configured. Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in .env."},
        )
    sid = _get_or_create_session_id(request)
    oauth = _build_oauth()
    auth_url = oauth.get_authorize_url(state=sid)
    resp = RedirectResponse(url=auth_url)
    resp.set_cookie("aero_sid", sid, httponly=True, samesite="lax")
    return resp


@app.get("/auth/callback")
def auth_callback(request: Request, code: str | None = None, state: str | None = None, error: str | None = None) -> Response:
    if error:
        return RedirectResponse(url=f"/?oauth=error&reason={error}")
    if not _oauth_configured() or not code:
        return RedirectResponse(url="/?oauth=disabled")

    sid = _get_or_create_session_id(request, state)
    oauth = _build_oauth()
    try:
        token_info = oauth.get_access_token(code, check_cache=False)
    except Exception:
        return RedirectResponse(url="/?oauth=error&reason=token_exchange_failed")
    request.app.state.session_tokens[sid] = token_info

    resp = RedirectResponse(url="/?oauth=connected")
    resp.set_cookie("aero_sid", sid, httponly=True, samesite="lax")
    return resp


@app.post("/auth/logout")
def auth_logout(request: Request, response: Response) -> dict[str, Any]:
    sid = request.cookies.get("aero_sid", "")
    if sid:
        request.app.state.session_tokens.pop(sid, None)
    return {"status": "logged_out"}


def _get_spotify_client(request: Request):
    if not _oauth_configured():
        raise HTTPException(
            status_code=503,
            detail="Spotify OAuth is not configured in .env.",
        )
    sid = request.cookies.get("aero_sid", "")
    token_info = request.app.state.session_tokens.get(sid)
    if not token_info:
        raise HTTPException(status_code=401, detail="Connect your Spotify account first.")

    oauth = _build_oauth()
    if oauth.is_token_expired(token_info):
        token_info = oauth.refresh_access_token(token_info["refresh_token"])
        request.app.state.session_tokens[sid] = token_info
    return spotipy.Spotify(auth=token_info["access_token"])


@app.get("/api/me/playlists")
def get_my_playlists(request: Request) -> dict[str, Any]:
    sp = _get_spotify_client(request)
    raw = sp.current_user_playlists(limit=50)
    playlists = [
        {
            "id": p["id"],
            "name": p["name"],
            "tracks_total": p.get("tracks", {}).get("total", 0),
        }
        for p in raw.get("items", [])
        if p and p.get("id")
    ]
    return {"playlists": playlists}


@app.post("/api/playlists/{playlist_id}/add")
def add_track_to_playlist(playlist_id: str, body: AddToPlaylistRequest, request: Request) -> dict[str, Any]:
    sp = _get_spotify_client(request)
    uri = body.track_id if body.track_id.startswith("spotify:track:") else f"spotify:track:{body.track_id}"
    sp.playlist_add_items(playlist_id, [uri])
    return {"status": "added", "playlist_id": playlist_id, "track_uri": uri}
