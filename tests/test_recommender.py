"""Unit and integration tests for Phase 2 recommender (src/recommender.py)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.recommender import (
    OUTPUT_COLS,
    SERENDIPITY_MAX_SIM,
    SERENDIPITY_MIN_SIM,
    CustomKMeans,
    SpotifyRecommender,
    cosine_similarity,
    select_optimal_kmeans,
)


def test_no_sklearn_cluster_imports() -> None:
    source = Path("src/recommender.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sklearn.cluster" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "sklearn.cluster" not in module


def test_cosine_similarity_exact_and_zero_norm() -> None:
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    B = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])

    sims = cosine_similarity(A, B)
    assert sims.shape == (3, 3)
    assert np.isclose(sims[0, 0], 1.0)
    assert np.isclose(sims[0, 1], 0.0)
    assert np.isclose(sims[0, 2], -1.0)
    assert np.isclose(sims[1, 0], 1.0 / np.sqrt(2.0))
    assert np.all(sims[2, :] == 0.0)
    assert not np.isnan(sims).any()


def test_custom_kmeans_separates_clusters_and_elbow() -> None:
    rng = np.random.default_rng(0)
    c1 = rng.normal(loc=[-10.0, 0.0], scale=0.2, size=(6, 2))
    c2 = rng.normal(loc=[10.0, 0.0], scale=0.2, size=(6, 2))
    c3 = rng.normal(loc=[0.0, 12.0], scale=0.2, size=(6, 2))
    X = np.vstack([c1, c2, c3])

    km = CustomKMeans(n_clusters=3, random_state=42).fit(X)
    assert km.centroids_ is not None and km.centroids_.shape == (3, 2)
    assert km.labels_ is not None and len(km.labels_) == 18
    assert km.inertia_ < 10.0

    # Each block of 6 points should share a single cluster label
    for start in (0, 6, 12):
        assert len(set(km.labels_[start : start + 6])) == 1

    # Elbow follows the exact rule: stops as soon as relative drop < 15% or at max_k
    best_model, curve = select_optimal_kmeans(X, min_rel_drop=0.15, random_state=42)
    assert 1 <= best_model.n_clusters <= 5
    assert curve[0]["k"] == 1 and curve[0]["rel_drop"] is None
    for point in curve[1:]:
        assert point["rel_drop"] is not None
        if point["k"] <= best_model.n_clusters:
            assert point["rel_drop"] >= 0.15
        else:
            assert point["rel_drop"] < 0.15
    assert all(curve[i]["inertia"] >= curve[i + 1]["inertia"] - 1e-9 for i in range(len(curve) - 1))


def test_kmeans_empty_and_tiny_playlists() -> None:
    with pytest.raises(ValueError):
        select_optimal_kmeans(np.empty((0, 3)))

    tiny = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model, curve = select_optimal_kmeans(tiny)
    assert model.n_clusters == 1
    assert len(curve) == 1
    assert model.labels_ is not None and len(model.labels_) == 2


def test_recommender_exclusions_diversity_and_serendipity() -> None:
    """Synthetic catalog verifying proportional allocation, exclusion, 1/artist, and serendipity."""
    # Cluster A (size 6): near [1, 0, 0]
    # Cluster B (size 3): near [0, 1, 0]
    rows: list[dict] = []
    vecs: list[list[float]] = []

    def add_track(
        tid: str,
        title: str,
        artist: str,
        genre: str,
        pop: int,
        vec: list[float],
    ) -> None:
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

    # Input playlist (6 rock tracks at [1, 0, 0] + 3 ambient tracks at [0, 1, 0])
    # Exact cluster centers ensure Elbow stops cleanly at k=2 with 6:3 sizes.
    playlist_ids: list[str] = []
    for i in range(6):
        tid = f"in_a_{i}"
        playlist_ids.append(tid)
        add_track(tid, f"InRock {i}", f"RockBand {i}", "rock", 70, [1.0, 0.0, 0.0])
    for i in range(3):
        tid = f"in_b_{i}"
        playlist_ids.append(tid)
        add_track(tid, f"InAmb {i}", f"AmbArtist {i}", "ambient", 60, [0.0, 1.0, 0.0])

    # Duplicate of input track under a DIFFERENT track_id (must still be excluded!)
    add_track("dup_id_in_a_0", "  inrock 0 ", "ROCKBAND 0", "rock", 99, [1.0, 0.0, 0.0])

    # Candidates for Cluster A (include repeated artist to verify max 1/artist)
    for i in range(8):
        artist = "SharedArtist" if i < 3 else f"CandRock {i}"
        add_track(f"cand_a_{i}", f"CandRockSong {i}", artist, "rock", 80 - i, [1.0, 0.01 * i, 0.0])

    # Candidates for Cluster B
    for i in range(5):
        add_track(f"cand_b_{i}", f"CandAmbSong {i}", f"CandAmb {i}", "ambient", 75 - i, [0.01 * i, 1.0, 0.0])

    # Cross-genre serendipity candidates: one inside [0.40, 0.65] similarity to [1,0,0]
    # cos([0.52, 0.0, sqrt(1-0.52^2)], [1, 0, 0]) = 0.52
    add_track("ser_low_pop", "Jazz Low", "JazzA", "jazz", 20, [0.50, 0.0, float(np.sqrt(1 - 0.50**2))])
    add_track("ser_high_pop", "Jazz High", "JazzB", "jazz", 92, [0.52, 0.0, float(np.sqrt(1 - 0.52**2))])
    add_track("ser_too_close", "Jazz Close", "JazzC", "jazz", 99, [0.95, 0.0, float(np.sqrt(1 - 0.95**2))])

    recommender = SpotifyRecommender(np.array(vecs, dtype=np.float32), pd.DataFrame(rows))
    result = recommender.recommend(playlist_ids, top_k=10, serendipity=True)

    recs = result.recommendations
    assert result.optimal_k == 2
    assert list(recs.columns) == OUTPUT_COLS
    assert len(recs) == 10

    # Strict exclusion: no input IDs and no (clean_title, clean_artist) duplicate
    assert set(recs["track_id"]).isdisjoint(set(playlist_ids))
    assert "dup_id_in_a_0" not in set(recs["track_id"])

    # Max 1 song per artist
    assert recs["artists"].nunique() == len(recs)

    # Exactly 1 serendipity pick, cross-genre, highest quality in [0.40, 0.65] band
    ser_rows = recs[recs["is_serendipity"]]
    assert len(ser_rows) == 1
    ser = ser_rows.iloc[0]
    assert ser["track_id"] == "ser_high_pop"
    assert ser["track_genre"] == "jazz"
    assert SERENDIPITY_MIN_SIM <= ser["similarity_score"] <= SERENDIPITY_MAX_SIM

    # Regular 9 slots allocated proportionally (6:3 => 6 from larger, 3 from smaller)
    reg_rows = recs[~recs["is_serendipity"]]
    assert len(reg_rows) == 9
    counts = reg_rows["cluster_id"].value_counts().to_dict()
    assert sorted(counts.values()) == [3, 6]


def test_real_catalog_recommendation() -> None:
    """Integration test against the real Phase 1 artifacts when present."""
    vectors_path = Path("artifacts/track_vectors.parquet")
    meta_path = Path("artifacts/tracks_meta.parquet")
    if not (vectors_path.exists() and meta_path.exists()):
        pytest.skip("Phase 1 artifacts not found.")

    recommender = SpotifyRecommender.from_artifacts(vectors_path, meta_path)
    meta = recommender.meta_df

    # 12 mixed-genre tracks (acoustic + edm + classical)
    parts = [
        meta[meta["track_genre"].str.contains("acoustic", case=False, na=False)].head(4),
        meta[meta["track_genre"].str.contains("edm", case=False, na=False)].head(4),
        meta[meta["track_genre"].str.contains("classical", case=False, na=False)].head(4),
    ]
    playlist = pd.concat(parts, ignore_index=True)
    playlist_ids = playlist["track_id"].tolist()

    result = recommender.recommend(playlist_ids, top_k=10, serendipity=True)
    recs = result.recommendations

    assert len(recs) == 10
    assert list(recs.columns) == OUTPUT_COLS
    assert 1 <= result.optimal_k <= 5
    assert set(recs["track_id"]).isdisjoint(set(playlist_ids))
    assert recs["is_serendipity"].sum() == 1

    ser = recs[recs["is_serendipity"]].iloc[0]
    assert SERENDIPITY_MIN_SIM <= ser["similarity_score"] <= SERENDIPITY_MAX_SIM
