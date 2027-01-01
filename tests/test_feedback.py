"""Unit tests for Phase 3 feedback loop (src/feedback.py) and metrics (src/evaluate.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import artist_diversity, ndcg_at_k, recall_at_k
from src.feedback import (
    BOOSTED_SERENDIPITY_SLOTS,
    BASE_SERENDIPITY_SLOTS,
    FeedbackStore,
    apply_rocchio_feedback,
    recommend_with_feedback,
)
from src.recommender import SpotifyRecommender


def test_feedback_store_sqlite_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "feedback.db"
    store = FeedbackStore(db_path)

    store.record_feedback("sess-1", "t1", 0, 1)
    store.record_feedback("sess-1", "t2", 1, -1)
    store.record_feedback("sess-2", "t3", 0, -1)

    with pytest.raises(ValueError):
        store.record_feedback("sess-1", "t4", 0, 0)

    s1_events = store.get_session_feedback("sess-1")
    assert len(s1_events) == 2
    assert [e["track_id"] for e in s1_events] == ["t1", "t2"]
    assert [e["rating"] for e in s1_events] == [1, -1]
    assert store.get_disliked_track_ids("sess-1") == {"t2"}
    assert store.get_disliked_track_ids("sess-2") == {"t3"}

    removed = store.clear_session("sess-1")
    assert removed == 2
    assert store.get_session_feedback("sess-1") == []
    assert len(store.get_session_feedback("sess-2")) == 1


def test_apply_rocchio_feedback_math_and_serendipity_boost() -> None:
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    orig_copy = centroids.copy()
    vectors = {
        "liked": np.array([3.0, 4.0], dtype=np.float64),
        "disliked_1": np.array([1.0, 2.0], dtype=np.float64),
        "disliked_2": np.array([2.0, 2.0], dtype=np.float64),
    }

    # Single like + single dislike -> serendipity stays at 1
    events_one_dislike = [
        {"track_id": "liked", "cluster_id": 0, "rating": 1},
        {"track_id": "disliked_1", "cluster_id": 1, "rating": -1},
    ]
    upd = apply_rocchio_feedback(centroids, events_one_dislike, vectors, alpha=0.25, beta=0.30)

    # Original array not mutated
    assert np.array_equal(centroids, orig_copy)
    # Cluster 0: [1,0] + 0.25 * ([3,4] - [1,0]) = [1.5, 1.0]
    assert np.allclose(upd.updated_centroids[0], [1.5, 1.0])
    # Cluster 1: [0,1] - 0.30 * ([1,2] - [0,1]) = [-0.3, 0.7]
    assert np.allclose(upd.updated_centroids[1], [-0.3, 0.7])
    assert upd.excluded_track_ids == {"disliked_1"}
    assert upd.serendipity_slots == BASE_SERENDIPITY_SLOTS
    assert upd.n_likes == 1 and upd.n_dislikes == 1

    # Two dislikes -> serendipity boosted to 2
    events_two_dislikes = events_one_dislike + [
        {"track_id": "disliked_2", "cluster_id": 1, "rating": -1},
    ]
    upd2 = apply_rocchio_feedback(centroids, events_two_dislikes, vectors, alpha=0.25, beta=0.30)
    assert upd2.excluded_track_ids == {"disliked_1", "disliked_2"}
    assert upd2.serendipity_slots == BOOSTED_SERENDIPITY_SLOTS
    assert upd2.n_dislikes == 2


    # Empty feedback leaves centroids unchanged and does not crash
    empty_upd = apply_rocchio_feedback(centroids, [], vectors)
    assert np.array_equal(empty_upd.updated_centroids, orig_copy)
    assert empty_upd.excluded_track_ids == set()
    assert empty_upd.serendipity_slots == BASE_SERENDIPITY_SLOTS
    assert empty_upd.n_likes == 0 and empty_upd.n_dislikes == 0


def test_recommend_with_feedback_excludes_disliked_and_boosts_serendipity() -> None:
    rows: list[dict] = []
    vecs: list[list[float]] = []

    def add(tid: str, title: str, artist: str, genre: str, pop: int, vec: list[float]) -> None:
        rows.append(
            {
                "track_id": tid,
                "track_name": title,
                "artists": artist,
                "album_name": "Album",
                "popularity": pop,
                "track_genre": genre,
                "clean_title": title.strip().lower(),
                "clean_artist": artist.strip().lower(),
            }
        )
        vecs.append(vec)

    playlist_ids = []
    for i in range(6):
        tid = f"in_{i}"
        playlist_ids.append(tid)
        add(tid, f"InSong {i}", f"InArtist {i}", "rock", 70, [1.0, 0.0, 0.0])

    # Regular candidates
    for i in range(10):
        add(f"cand_{i}", f"Cand {i}", f"CandArtist {i}", "rock", 80 - i, [0.99, 0.01 * i, 0.0])

    # Cross-genre serendipity candidates inside [0.40, 0.65] similarity band
    add("ser_1", "Jazz 1", "JazzA", "jazz", 90, [0.55, 0.0, float(np.sqrt(1 - 0.55**2))])
    add("ser_2", "Blues 1", "BluesA", "blues", 85, [0.50, 0.0, float(np.sqrt(1 - 0.50**2))])

    rec = SpotifyRecommender(np.array(vecs, dtype=np.float32), pd.DataFrame(rows))
    events = [
        {"track_id": "cand_0", "cluster_id": 0, "rating": -1},
        {"track_id": "cand_1", "cluster_id": 0, "rating": -1},
    ]
    df, update = recommend_with_feedback(rec, playlist_ids, events, top_k=10)

    assert len(df) == 10
    assert "cand_0" not in set(df["track_id"])
    assert "cand_1" not in set(df["track_id"])
    assert update.serendipity_slots == 2
    assert int(df["is_serendipity"].sum()) == 2


def test_evaluation_metrics() -> None:
    gt = {"a", "b", "c"}
    recs = ["x", "a", "y", "z", "b"]

    assert np.isclose(recall_at_k(recs, gt, k=5), 2 / 3)
    expected_dcg = (1.0 / np.log2(3)) + (1.0 / np.log2(6))
    expected_idcg = (1.0 / np.log2(2)) + (1.0 / np.log2(3)) + (1.0 / np.log2(4))
    assert np.isclose(ndcg_at_k(recs, gt, k=5), expected_dcg / expected_idcg)
    assert np.isclose(artist_diversity(["A", "B", "a", "C", "D"], k=5), 0.8)
