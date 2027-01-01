"""Phase 3: Online adaptive feedback loop with SQLite persistence & Rocchio updates."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np
import pandas as pd

from src.recommender import (
    ELBOW_MIN_REL_DROP,
    OUTPUT_COLS,
    SERENDIPITY_MAX_SIM,
    SERENDIPITY_MIN_SIM,
    SpotifyRecommender,
    _allocate_slots,
    cosine_similarity,
    select_optimal_kmeans,
)

DEFAULT_DB_PATH = Path("data/feedback.db")
DEFAULT_ALPHA: float = 0.25
DEFAULT_BETA: float = 0.30
BASE_SERENDIPITY_SLOTS: int = 1
BOOSTED_SERENDIPITY_SLOTS: int = 2
DISLIKE_BOOST_THRESHOLD: int = 2


# ---------------------------------------------------------------------------
# SQLite persistence layer
# ---------------------------------------------------------------------------
class FeedbackStore:
    """SQLite persistence for session-level thumbs-up / thumbs-down feedback."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    cluster_id INTEGER NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_session ON feedback (session_id)"
            )
            conn.commit()

    def record_feedback(
        self,
        session_id: str,
        track_id: str,
        cluster_id: int,
        rating: int,
        timestamp: str | None = None,
    ) -> dict[str, str | int]:
        """Persist a single feedback event (+1 thumbs up, -1 thumbs down)."""
        if rating not in (-1, 1):
            raise ValueError(f"rating must be +1 or -1, got {rating}")
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO feedback (session_id, track_id, cluster_id, rating, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(session_id), str(track_id), int(cluster_id), int(rating), ts),
            )
            conn.commit()
            row_id = int(cursor.lastrowid) if cursor.lastrowid is not None else -1
        return {
            "id": row_id,
            "session_id": str(session_id),
            "track_id": str(track_id),
            "cluster_id": int(cluster_id),
            "rating": int(rating),
            "timestamp": ts,
        }

    def get_session_feedback(self, session_id: str) -> list[dict[str, str | int]]:
        """Retrieve all feedback events for a session in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, track_id, cluster_id, rating, timestamp
                FROM feedback
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (str(session_id),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_disliked_track_ids(self, session_id: str) -> set[str]:
        """Return track_ids with thumbs-down (-1) ratings in this session."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT track_id
                FROM feedback
                WHERE session_id = ? AND rating = -1
                """,
                (str(session_id),),
            ).fetchall()
        return {str(row["track_id"]) for row in rows}

    def clear_session(self, session_id: str) -> int:
        """Delete all feedback events for a session and return number removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM feedback WHERE session_id = ?",
                (str(session_id),),
            )
            conn.commit()
            return int(cursor.rowcount)


# ---------------------------------------------------------------------------
# Rocchio Relevance Feedback
# ---------------------------------------------------------------------------
@dataclass
class RocchioUpdate:
    updated_centroids: np.ndarray
    excluded_track_ids: set[str]
    serendipity_slots: int
    n_likes: int
    n_dislikes: int


def apply_rocchio_feedback(
    centroids: np.ndarray,
    feedback_events: Iterable[Mapping[str, object]],
    track_vectors: Mapping[str, np.ndarray],
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
) -> RocchioUpdate:
    """Apply Rocchio relevance feedback updates to cluster centroids.

    For each event:
      - rating == +1 (thumbs up):   c = c + alpha * (v - c)
      - rating == -1 (thumbs down): c = c - beta  * (v - c), and exclude track_id

    Multiple thumbs-down events (>= 2) boost the serendipity/exploration quota
    from 1 slot to 2 slots.
    """
    updated = np.array(centroids, dtype=np.float64, copy=True)
    if updated.ndim != 2:
        raise ValueError("centroids must be a 2D array of shape (n_clusters, n_features).")

    n_clusters = updated.shape[0]
    excluded_track_ids: set[str] = set()
    n_likes = 0
    n_dislikes = 0

    for event in feedback_events:
        track_id = str(event["track_id"])
        cluster_id = int(event["cluster_id"])
        rating = int(event["rating"])

        if rating not in (-1, 1):
            raise ValueError(f"rating must be +1 or -1, got {rating}")

        if rating == -1:
            excluded_track_ids.add(track_id)
            n_dislikes += 1
        else:
            n_likes += 1

        if track_id not in track_vectors:
            continue
        if not (0 <= cluster_id < n_clusters):
            continue

        vec = np.asarray(track_vectors[track_id], dtype=np.float64)
        c = updated[cluster_id]
        if rating == 1:
            updated[cluster_id] = c + alpha * (vec - c)
        else:
            updated[cluster_id] = c - beta * (vec - c)

    serendipity_slots = (
        BOOSTED_SERENDIPITY_SLOTS
        if n_dislikes >= DISLIKE_BOOST_THRESHOLD
        else BASE_SERENDIPITY_SLOTS
    )

    return RocchioUpdate(
        updated_centroids=updated,
        excluded_track_ids=excluded_track_ids,
        serendipity_slots=serendipity_slots,
        n_likes=n_likes,
        n_dislikes=n_dislikes,
    )


def recommend_with_feedback(
    recommender: SpotifyRecommender,
    playlist_track_ids: Iterable[str],
    feedback_events: Iterable[Mapping[str, object]],
    top_k: int = 10,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    min_rel_drop: float = ELBOW_MIN_REL_DROP,
    random_state: int = 42,
) -> tuple[pd.DataFrame, RocchioUpdate]:
    """Generate recommendations adapted with Rocchio feedback and dynamic serendipity."""
    playlist_indices = recommender._resolve_playlist_indices(playlist_track_ids)
    if not playlist_indices:
        raise ValueError("None of the input playlist track_ids were found in the catalog.")

    playlist_vecs = recommender.vectors[playlist_indices]
    playlist_meta = recommender.meta_df.iloc[playlist_indices]

    kmeans, _ = select_optimal_kmeans(
        playlist_vecs,
        min_rel_drop=min_rel_drop,
        random_state=random_state,
    )
    assert kmeans.centroids_ is not None and kmeans.labels_ is not None

    events_list = list(feedback_events)
    track_vec_map: dict[str, np.ndarray] = {}
    for ev in events_list:
        tid = str(ev["track_id"])
        idx = recommender._id_to_idx.get(tid)
        if idx is not None:
            track_vec_map[tid] = recommender.vectors[idx]

    rocchio = apply_rocchio_feedback(
        centroids=kmeans.centroids_,
        feedback_events=events_list,
        track_vectors=track_vec_map,
        alpha=alpha,
        beta=beta,
    )

    excluded_ids: set[str] = {str(t) for t in playlist_meta["track_id"]} | rocchio.excluded_track_ids
    excluded_title_artist: set[tuple[str, str]] = {
        (str(t).strip().lower(), str(a).strip().lower())
        for t, a in zip(playlist_meta["clean_title"], playlist_meta["clean_artist"])
    }
    input_genres: set[str] = set()
    for idx in playlist_indices:
        input_genres.update(recommender._genre_sets[idx])

    labels = kmeans.labels_
    cluster_sizes = {int(cid): int(np.sum(labels == cid)) for cid in range(kmeans.n_clusters)}
    primary_cluster_id = max(cluster_sizes.keys(), key=lambda cid: (cluster_sizes[cid], -cid))

    sim_matrix = cosine_similarity(rocchio.updated_centroids, recommender.vectors)

    n_serendipity = min(rocchio.serendipity_slots, max(0, top_k - 1))
    n_regular = top_k - n_serendipity
    slot_allocation = _allocate_slots(cluster_sizes, n_regular)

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

    def _make_record(idx: int, cid: int, score: float, is_serendipity: bool) -> dict:
        row = recommender.meta_df.iloc[idx]
        return {
            "track_id": str(row["track_id"]),
            "track_name": str(row["track_name"]),
            "artists": str(row["artists"]),
            "track_genre": str(row["track_genre"]),
            "similarity_score": round(float(score), 6),
            "cluster_id": int(cid),
            "is_serendipity": bool(is_serendipity),
        }

    sorted_orders = {cid: np.argsort(-sim_matrix[cid]) for cid in range(kmeans.n_clusters)}
    recs: list[dict] = []

    def _pick_from_cluster(cid: int, needed: int) -> list[dict]:
        picks: list[dict] = []
        sims = sim_matrix[cid]
        for idx in sorted_orders[cid]:
            idx_int = int(idx)
            if not _is_eligible(idx_int):
                continue
            chosen_indices.add(idx_int)
            used_artists.update(recommender._artist_sets[idx_int])
            picks.append(_make_record(idx_int, cid, float(sims[idx_int]), is_serendipity=False))
            if len(picks) >= needed:
                break
        return picks

    for cid in sorted(cluster_sizes.keys(), key=lambda c: (-cluster_sizes[c], c)):
        if slot_allocation[cid] > 0:
            recs.extend(_pick_from_cluster(cid, slot_allocation[cid]))

    # Cross-genre serendipity picks (1 normally, 2 after >=2 thumbs-down events)
    if n_serendipity > 0:
        primary_sims = sim_matrix[primary_cluster_id]
        midpoint = 0.5 * (SERENDIPITY_MIN_SIM + SERENDIPITY_MAX_SIM)
        in_band: list[int] = []
        fallback: list[int] = []
        for idx in range(len(recommender.meta_df)):
            if not recommender._genre_sets[idx].isdisjoint(input_genres):
                continue
            if not _is_eligible(idx):
                continue
            sim_val = float(primary_sims[idx])
            if SERENDIPITY_MIN_SIM <= sim_val <= SERENDIPITY_MAX_SIM:
                in_band.append(idx)
            else:
                fallback.append(idx)

        in_band.sort(
            key=lambda idx: (
                recommender._popularities[idx],
                -abs(float(primary_sims[idx]) - midpoint),
            ),
            reverse=True,
        )
        fallback.sort(
            key=lambda idx: (
                -abs(float(primary_sims[idx]) - midpoint),
                recommender._popularities[idx],
            ),
            reverse=True,
        )

        added = 0
        for idx in in_band + fallback:
            if not _is_eligible(idx):
                continue
            chosen_indices.add(idx)
            used_artists.update(recommender._artist_sets[idx])
            recs.append(
                _make_record(idx, primary_cluster_id, float(primary_sims[idx]), is_serendipity=True)
            )
            added += 1
            if added >= n_serendipity:
                break

    if len(recs) < top_k:
        recs.extend(_pick_from_cluster(primary_cluster_id, top_k - len(recs)))

    return pd.DataFrame(recs, columns=OUTPUT_COLS), rocchio
