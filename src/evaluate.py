"""Phase 3: Offline evaluation benchmark comparing Naive Baseline vs. Sub-Vibe K-Means.

Uses industry-standard 1-in-100 candidate ranking evaluation over 50 cohesive
multi-vibe playlists (18–24 tracks, 2–3 distinct seed sub-vibes each) with a
strictly leak-free 80/20 split:
  - Only the 80% visible `train_track_ids` are seen during clustering and
    exclusion filtering.
  - The 20% `hidden_truth_ids` are placed into a 100-song candidate pool
    alongside random negative distractors from the rest of the catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.recommender import (
    DEFAULT_META_PATH,
    DEFAULT_VECTORS_PATH,
    SpotifyRecommender,
    _allocate_slots,
    _parse_genres,
    cosine_similarity,
    select_optimal_kmeans,
)


# ---------------------------------------------------------------------------
# Ranking & diversity metrics
# ---------------------------------------------------------------------------
def recall_at_k(recommended_ids: Sequence[str], ground_truth_ids: set[str], k: int = 10) -> float:
    """Fraction of held-out ground-truth tracks recovered in top-k recommendations."""
    if not ground_truth_ids:
        return 0.0
    hits = sum(1 for tid in recommended_ids[:k] if tid in ground_truth_ids)
    return hits / len(ground_truth_ids)


def ndcg_at_k(recommended_ids: Sequence[str], ground_truth_ids: set[str], k: int = 10) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at k."""
    if not ground_truth_ids:
        return 0.0
    top_k = list(recommended_ids[:k])
    dcg = 0.0
    for rank_idx, tid in enumerate(top_k):
        if tid in ground_truth_ids:
            dcg += 1.0 / np.log2(rank_idx + 2)
    ideal_hits = min(k, len(ground_truth_ids))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def artist_diversity(artists: Sequence[str], k: int = 10) -> float:
    """Unique artists divided by k."""
    subset = list(artists[:k])
    if not subset:
        return 0.0
    unique_count = len({str(a).strip().lower() for a in subset})
    return unique_count / float(k)


# ---------------------------------------------------------------------------
# Realistic cohesive multi-vibe playlist generator
# ---------------------------------------------------------------------------
def build_cohesive_playlists(
    recommender: SpotifyRecommender,
    n_playlists: int = 50,
    min_per_vibe: int = 6,
    max_per_vibe: int = 8,
    random_state: int = 42,
) -> list[list[str]]:
    """Build realistic playlists by sampling 2–3 distinct cohesive sub-vibes.

    For each playlist, picks 2–3 distinct genres, chooses a random seed track in
    each genre, and gathers its nearest cosine neighbors within that same genre
    (6–8 tracks per vibe, 12–24 tracks total; capped/selected so each playlist
    contains 18–24 tracks when 3 vibes are sampled or 12–16 for 2 vibes).
    """
    rng = np.random.default_rng(random_state)

    # Index catalog indices by genre
    genre_to_indices: dict[str, list[int]] = {}
    for idx, g_set in enumerate(recommender._genre_sets):
        for g in g_set:
            genre_to_indices.setdefault(g, []).append(idx)

    eligible_genres = sorted([g for g, idxs in genre_to_indices.items() if len(idxs) >= 40])
    if len(eligible_genres) < 3:
        raise ValueError("Not enough eligible genres in catalog to build test playlists.")

    playlists: list[list[str]] = []
    # Pre-normalize catalog vectors once for fast neighbor sampling
    norms = np.maximum(np.linalg.norm(recommender.vectors, axis=1, keepdims=True), 1e-12)
    unit_vecs = recommender.vectors / norms

    for _ in range(n_playlists):
        n_vibes = int(rng.integers(2, 4))  # 2 or 3 distinct sub-vibes
        tracks_per_vibe = (
            int(rng.integers(min_per_vibe, max_per_vibe + 1))
            if n_vibes == 3
            else int(rng.integers(9, 12))  # 2 vibes x 9–11 = 18–22 tracks total
        )
        chosen_genres = list(rng.choice(eligible_genres, size=n_vibes, replace=False))

        picked_indices: list[int] = []
        picked_set: set[int] = set()

        for genre in chosen_genres:
            genre_pool = [i for i in genre_to_indices[genre] if i not in picked_set]
            if len(genre_pool) < tracks_per_vibe:
                continue
            seed_idx = int(rng.choice(genre_pool))
            pool_arr = np.array(genre_pool, dtype=np.int64)
            sims = unit_vecs[pool_arr] @ unit_vecs[seed_idx]

            # Sample cohesively from the top ~25 nearest tracks in this genre
            top_n = min(len(pool_arr), max(tracks_per_vibe * 2, 20))
            top_local = np.argsort(-sims)[:top_n]
            chosen_local = rng.choice(top_local, size=tracks_per_vibe, replace=False)
            for loc in chosen_local:
                cand_idx = int(pool_arr[loc])
                if cand_idx not in picked_set:
                    picked_indices.append(cand_idx)
                    picked_set.add(cand_idx)

        if len(picked_indices) >= 12:
            playlists.append([recommender._track_ids[i] for i in picked_indices])

    return playlists


# ---------------------------------------------------------------------------
# Candidate-pool rankers (1-in-100 pool, ZERO exclusion leakage)
# ---------------------------------------------------------------------------
def _rank_naive_baseline_pool(
    train_vectors: np.ndarray,
    pool_vectors: np.ndarray,
    pool_track_ids: list[str],
    pool_artists: list[str],
    train_exclusion_ids: set[str],
    top_k: int = 10,
) -> tuple[list[str], list[str]]:
    """Single-centroid (k=1) cosine ranking over the 100-song candidate pool."""
    centroid = train_vectors.mean(axis=0, keepdims=True)
    sims = cosine_similarity(centroid, pool_vectors)[0]
    order = np.argsort(-sims)

    rec_ids: list[str] = []
    rec_artists: list[str] = []
    for idx in order:
        i = int(idx)
        tid = pool_track_ids[i]
        # ONLY exclude train_track_ids (never hidden_truth_ids!)
        if tid in train_exclusion_ids:
            continue
        rec_ids.append(tid)
        rec_artists.append(pool_artists[i])
        if len(rec_ids) >= top_k:
            break
    return rec_ids, rec_artists


def _rank_subvibe_kmeans_pool(
    train_vectors: np.ndarray,
    pool_vectors: np.ndarray,
    pool_track_ids: list[str],
    pool_artists: list[str],
    pool_artist_sets: list[set[str]],
    train_exclusion_ids: set[str],
    top_k: int = 10,
    random_state: int = 42,
) -> tuple[list[str], list[str]]:
    """Sub-vibe CustomKMeans + proportional allocation + max-1-per-artist over pool."""
    kmeans, _ = select_optimal_kmeans(train_vectors, random_state=random_state)
    assert kmeans.centroids_ is not None and kmeans.labels_ is not None

    labels = kmeans.labels_
    cluster_sizes = {int(cid): int(np.sum(labels == cid)) for cid in range(kmeans.n_clusters)}
    slot_allocation = _allocate_slots(cluster_sizes, top_k)

    sim_matrix = cosine_similarity(kmeans.centroids_, pool_vectors)
    sorted_orders = {cid: np.argsort(-sim_matrix[cid]) for cid in range(kmeans.n_clusters)}

    chosen_indices: set[int] = set()
    used_artists: set[str] = set()
    rec_ids: list[str] = []
    rec_artists: list[str] = []

    def _pick(cid: int, needed: int) -> None:
        picked = 0
        for idx in sorted_orders[cid]:
            i = int(idx)
            if i in chosen_indices:
                continue
            tid = pool_track_ids[i]
            # ONLY exclude train_track_ids (never hidden_truth_ids!)
            if tid in train_exclusion_ids:
                continue
            a_set = pool_artist_sets[i]
            if a_set and not a_set.isdisjoint(used_artists):
                continue
            chosen_indices.add(i)
            used_artists.update(a_set)
            rec_ids.append(tid)
            rec_artists.append(pool_artists[i])
            picked += 1
            if picked >= needed:
                break

    for cid in sorted(cluster_sizes.keys(), key=lambda c: (-cluster_sizes[c], c)):
        if slot_allocation[cid] > 0:
            _pick(cid, slot_allocation[cid])

    # Backfill if strict artist diversity left unfilled slots
    if len(rec_ids) < top_k:
        primary_cid = max(cluster_sizes.keys(), key=lambda c: (cluster_sizes[c], -c))
        for idx in sorted_orders[primary_cid]:
            i = int(idx)
            if i in chosen_indices:
                continue
            tid = pool_track_ids[i]
            if tid in train_exclusion_ids:
                continue
            chosen_indices.add(i)
            rec_ids.append(tid)
            rec_artists.append(pool_artists[i])
            if len(rec_ids) >= top_k:
                break

    return rec_ids, rec_artists


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
@dataclass
class BenchmarkMetrics:
    name: str
    recall_at_10: float
    ndcg_at_10: float
    artist_diversity: float


def run_benchmark(
    vectors_path: Path | str = DEFAULT_VECTORS_PATH,
    meta_path: Path | str = DEFAULT_META_PATH,
    n_playlists: int = 50,
    holdout_frac: float = 0.20,
    pool_size: int = 100,
    top_k: int = 10,
    random_state: int = 42,
) -> tuple[BenchmarkMetrics, BenchmarkMetrics]:
    """Run leak-free 1-in-100 candidate ranking benchmark."""
    recommender = SpotifyRecommender.from_artifacts(vectors_path, meta_path)
    playlists = build_cohesive_playlists(
        recommender,
        n_playlists=n_playlists,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)
    n_catalog = len(recommender._track_ids)

    base_recalls, base_ndcgs, base_divs = [], [], []
    sub_recalls, sub_ndcgs, sub_divs = [], [], []

    for playlist in playlists:
        # Strict 80/20 split: train_track_ids are visible, hidden_truth_ids are masked
        perm = rng.permutation(len(playlist))
        n_holdout = max(1, int(round(len(playlist) * holdout_frac)))
        holdout_pos = set(perm[:n_holdout].tolist())

        train_track_ids = [playlist[i] for i in range(len(playlist)) if i not in holdout_pos]
        hidden_truth_ids = [playlist[i] for i in holdout_pos]
        hidden_truth_set = set(hidden_truth_ids)

        # Exclusion filter contains ONLY the 80% visible train_track_ids
        train_exclusion_ids = set(train_track_ids)
        assert train_exclusion_ids.isdisjoint(hidden_truth_set)

        train_indices = [recommender._id_to_idx[tid] for tid in train_track_ids]
        truth_indices = [recommender._id_to_idx[tid] for tid in hidden_truth_ids]
        all_playlist_idx_set = set(train_indices) | set(truth_indices)

        # Build 100-song candidate pool: hidden_truth_ids + random negative distractors
        n_negatives = max(0, pool_size - len(truth_indices))
        neg_indices: list[int] = []
        while len(neg_indices) < n_negatives:
            cand = int(rng.integers(0, n_catalog))
            if cand not in all_playlist_idx_set:
                neg_indices.append(cand)
                all_playlist_idx_set.add(cand)

        pool_indices = truth_indices + neg_indices
        rng.shuffle(pool_indices)

        train_vecs = recommender.vectors[train_indices]
        pool_vecs = recommender.vectors[pool_indices]
        pool_track_ids = [recommender._track_ids[i] for i in pool_indices]
        pool_artists = [str(recommender.meta_df.iloc[i]["artists"]) for i in pool_indices]
        pool_artist_sets = [recommender._artist_sets[i] for i in pool_indices]

        # (a) Naive single-centroid baseline (k=1, no artist diversity)
        b_ids, b_artists = _rank_naive_baseline_pool(
            train_vecs, pool_vecs, pool_track_ids, pool_artists, train_exclusion_ids, top_k=top_k
        )
        base_recalls.append(recall_at_k(b_ids, hidden_truth_set, k=top_k))
        base_ndcgs.append(ndcg_at_k(b_ids, hidden_truth_set, k=top_k))
        base_divs.append(artist_diversity(b_artists, k=top_k))

        # (b) Sub-vibe CustomKMeans + proportional allocation + max-1-per-artist
        s_ids, s_artists = _rank_subvibe_kmeans_pool(
            train_vecs,
            pool_vecs,
            pool_track_ids,
            pool_artists,
            pool_artist_sets,
            train_exclusion_ids,
            top_k=top_k,
            random_state=random_state,
        )
        sub_recalls.append(recall_at_k(s_ids, hidden_truth_set, k=top_k))
        sub_ndcgs.append(ndcg_at_k(s_ids, hidden_truth_set, k=top_k))
        sub_divs.append(artist_diversity(s_artists, k=top_k))

    baseline_metrics = BenchmarkMetrics(
        name="Naive Single-Centroid (k=1)",
        recall_at_10=float(np.mean(base_recalls)),
        ndcg_at_10=float(np.mean(base_ndcgs)),
        artist_diversity=float(np.mean(base_divs)),
    )
    subvibe_metrics = BenchmarkMetrics(
        name="Sub-Vibe KMeans + Diversity",
        recall_at_10=float(np.mean(sub_recalls)),
        ndcg_at_10=float(np.mean(sub_ndcgs)),
        artist_diversity=float(np.mean(sub_divs)),
    )
    return baseline_metrics, subvibe_metrics


def print_comparison_table(
    baseline: BenchmarkMetrics,
    subvibe: BenchmarkMetrics,
    n_playlists: int,
    pool_size: int = 100,
) -> None:
    print("=" * 78)
    print(
        f"OFFLINE EVALUATION BENCHMARK ({n_playlists} cohesive playlists, 20% holdout, 1-in-{pool_size} pool)"
    )
    print("=" * 78)
    print(f"{'Model':<34} {'Recall@10':>11} {'NDCG@10':>11} {'Artist Div@10':>14}")
    print("-" * 78)
    for m in (baseline, subvibe):
        print(
            f"{m.name:<34} {m.recall_at_10:>11.4f} {m.ndcg_at_10:>11.4f} {m.artist_diversity:>14.4f}"
        )
    print("-" * 78)
    print(
        f"{'Delta (Sub-Vibe - Baseline)':<34} "
        f"{subvibe.recall_at_10 - baseline.recall_at_10:>+11.4f} "
        f"{subvibe.ndcg_at_10 - baseline.ndcg_at_10:>+11.4f} "
        f"{subvibe.artist_diversity - baseline.artist_diversity:>+14.4f}"
    )
    print("=" * 78)


def main() -> None:
    baseline, subvibe = run_benchmark(n_playlists=50, pool_size=100)
    print_comparison_table(baseline, subvibe, n_playlists=50, pool_size=100)


if __name__ == "__main__":
    main()
