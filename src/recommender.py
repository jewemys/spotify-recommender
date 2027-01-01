"""Phase 2: Pure-NumPy sub-vibe clustering and cosine similarity recommender.

Loads precomputed Phase 1 artifacts (`artifacts/track_vectors.parquet` and
`artifacts/tracks_meta.parquet`), discovers musical sub-vibes via a pure-NumPy
K-Means implementation with automatic Elbow selection, retrieves tracks with
vectorised cosine similarity, enforces playlist exclusion and max-1-song-per-
artist diversity, and reserves 1 slot for a cross-genre serendipity discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_VECTORS_PATH = Path("artifacts/track_vectors.parquet")
DEFAULT_META_PATH = Path("artifacts/tracks_meta.parquet")

OUTPUT_COLS: list[str] = [
    "track_id",
    "track_name",
    "artists",
    "track_genre",
    "similarity_score",
    "cluster_id",
    "is_serendipity",
]

SERENDIPITY_MIN_SIM: float = 0.40
SERENDIPITY_MAX_SIM: float = 0.65
ELBOW_MIN_REL_DROP: float = 0.15


# ---------------------------------------------------------------------------
# Pure-NumPy math utilities
# ---------------------------------------------------------------------------
def cosine_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute vectorized cosine similarity: (A @ B.T) / (||A|| * ||B||).

    Accepts 1D or 2D arrays and returns a 2D float64 array of shape
    (n_samples_A, n_samples_B). Zero-norm vectors safely yield 0.0.
    """
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)

    a_norms = np.linalg.norm(a, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b, axis=1, keepdims=True)
    denom = np.maximum(a_norms @ b_norms.T, 1e-12)
    sims = (a @ b.T) / denom
    # Zero out any rows/cols where an input vector had zero norm
    zero_a = (a_norms.ravel() == 0.0)
    zero_b = (b_norms.ravel() == 0.0)
    if np.any(zero_a):
        sims[zero_a, :] = 0.0
    if np.any(zero_b):
        sims[:, zero_b] = 0.0
    return sims


class CustomKMeans:
    """Pure-NumPy K-Means clustering with K-Means initialization."""

    def __init__(
        self,
        n_clusters: int = 3,
        tol: float = 1e-4,
        max_iter: int = 100,
        random_state: int = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        self.n_clusters = int(n_clusters)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Select initial centroids using K-Means++ D^2-weighted sampling."""
        n_samples = X.shape[0]
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=np.float64)

        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = X[first_idx]

        # Track minimum squared distance from each point to any chosen centroid
        closest_sq_dist = np.sum((X - centroids[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            total_dist = float(np.sum(closest_sq_dist))
            if total_dist <= 1e-12:
                # All points coincide with chosen centroids; sample uniformly
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_sq_dist / total_dist
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids[c] = X[next_idx]

            new_sq_dist = np.sum((X - centroids[c]) ** 2, axis=1)
            closest_sq_dist = np.minimum(closest_sq_dist, new_sq_dist)

        return centroids

    @staticmethod
    def _squared_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Compute pairwise squared Euclidean distances between X and centroids."""
        # Use expanded norm form clipped at 0 for numerical stability
        x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        c_sq = np.sum(centroids ** 2, axis=1, keepdims=True).T
        sq_dists = x_sq + c_sq - 2.0 * (X @ centroids.T)
        return np.maximum(sq_dists, 0.0)

    def fit(self, X: np.ndarray) -> "CustomKMeans":
        """Fit K-Means clustering to array X of shape (n_samples, n_features)."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if self.n_clusters > X_arr.shape[0]:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed n_samples ({X_arr.shape[0]})."
            )

        rng = np.random.default_rng(self.random_state)
        centroids = self._init_kmeans_pp(X_arr, rng)
        labels = np.zeros(X_arr.shape[0], dtype=np.int64)
        sq_dists = self._squared_distances(X_arr, centroids)

        for iteration in range(1, self.max_iter + 1):
            sq_dists = self._squared_distances(X_arr, centroids)
            labels = np.argmin(sq_dists, axis=1)

            new_centroids = np.empty_like(centroids)
            for c in range(self.n_clusters):
                members = X_arr[labels == c]
                if len(members) > 0:
                    new_centroids[c] = members.mean(axis=0)
                else:
                    # Handle empty cluster by reassigning to the farthest point
                    min_dists = np.min(sq_dists, axis=1)
                    farthest_idx = int(np.argmax(min_dists))
                    new_centroids[c] = X_arr[farthest_idx]

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            self.n_iter_ = iteration

            if shift < self.tol:
                break

        # Final assignment and inertia computation against final centroids
        sq_dists = self._squared_distances(X_arr, centroids)
        labels = np.argmin(sq_dists, axis=1)
        min_sq_dists = sq_dists[np.arange(X_arr.shape[0]), labels]

        self.centroids_ = centroids
        self.labels_ = labels
        self.inertia_ = float(np.sum(min_sq_dists))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each sample in X to the nearest fitted centroid."""
        if self.centroids_ is None:
            raise RuntimeError("CustomKMeans instance is not fitted yet.")
        X_arr = np.asarray(X, dtype=np.float64)
        sq_dists = self._squared_distances(X_arr, self.centroids_)
        return np.argmin(sq_dists, axis=1)


def select_optimal_kmeans(
    X: np.ndarray,
    min_rel_drop: float = ELBOW_MIN_REL_DROP,
    tol: float = 1e-4,
    max_iter: int = 100,
    random_state: int = 42,
) -> tuple[CustomKMeans, list[dict[str, float | int | None]]]:
    """Select optimal k via the Elbow / relative inertia-drop method.

    Tests k = 1 .. max_k where max_k = min(5, max(1, len(X) // 3)).
    Stops and selects k - 1 once the relative inertia reduction drops below
    `min_rel_drop` (default 15%), otherwise selects `max_k`.
    """
    n_samples = len(X)
    if n_samples == 0:
        raise ValueError("Cannot cluster an empty playlist.")

    max_k = min(5, max(1, n_samples // 3))
    inertia_curve: list[dict[str, float | int | None]] = []

    best_model: CustomKMeans | None = None
    prev_inertia: float | None = None

    for k in range(1, max_k + 1):
        model = CustomKMeans(
            n_clusters=k,
            tol=tol,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(X)

        if prev_inertia is None:
            inertia_curve.append({"k": k, "inertia": model.inertia_, "rel_drop": None})
            best_model = model
            prev_inertia = model.inertia_
            continue

        if prev_inertia <= 1e-12:
            inertia_curve.append({"k": k, "inertia": model.inertia_, "rel_drop": 0.0})
            break

        rel_drop = (prev_inertia - model.inertia_) / prev_inertia
        inertia_curve.append({"k": k, "inertia": model.inertia_, "rel_drop": rel_drop})

        if rel_drop < min_rel_drop:
            # Reduction fell below threshold; keep previous k (best_model)
            break

        best_model = model
        prev_inertia = model.inertia_

    assert best_model is not None
    return best_model, inertia_curve


# ---------------------------------------------------------------------------
# Helper utilities for normalization & slot allocation
# ---------------------------------------------------------------------------
def _parse_genres(genre_str: str) -> set[str]:
    if not isinstance(genre_str, str):
        return set()
    return {g.strip().lower() for g in genre_str.split(",") if g.strip()}


def _parse_artists(artist_str: str) -> set[str]:
    if not isinstance(artist_str, str):
        return set()
    return {a.strip().lower() for a in artist_str.split(";") if a.strip()}


def _allocate_slots(cluster_sizes: dict[int, int], total_slots: int) -> dict[int, int]:
    """Allocate `total_slots` proportionally across clusters using largest remainder."""
    if total_slots <= 0 or not cluster_sizes:
        return {cid: 0 for cid in cluster_sizes}

    total_items = sum(cluster_sizes.values())
    raw_quotas = {cid: (size / total_items) * total_slots for cid, size in cluster_sizes.items()}
    slots = {cid: int(np.floor(q)) for cid, q in raw_quotas.items()}
    remainder = total_slots - sum(slots.values())

    if remainder > 0:
        order = sorted(
            cluster_sizes.keys(),
            key=lambda cid: (raw_quotas[cid] - slots[cid], cluster_sizes[cid], -cid),
            reverse=True,
        )
        for cid in order[:remainder]:
            slots[cid] += 1

    return slots


def build_cluster_label(
    cluster_id: int,
    member_genre_sets: Iterable[set[str]],
    audio_means: dict[str, float] | None = None,
) -> tuple[str, list[str]]:
    """Generate a human-readable cluster label from dominant genre and audio profile.

    Example outputs:
      - "Cluster 1: Acoustic & Chill"
      - "Cluster 2: High-Energy Dance"
    """
    genre_counts: dict[str, int] = {}
    for g_set in member_genre_sets:
        for g in g_set:
            genre_counts[g] = genre_counts.get(g, 0) + 1

    top_genres = [g for g, _ in sorted(genre_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    primary_genre = top_genres[0].replace("-", " ").title() if top_genres else "Mixed"

    descriptor = ""
    if audio_means:
        energy = float(audio_means.get("audio__energy", 0.0))
        valence = float(audio_means.get("audio__valence", 0.0))
        acousticness = float(audio_means.get("audio__acousticness", 0.0))
        danceability = float(audio_means.get("audio__danceability", 0.0))
        instrumentalness = float(audio_means.get("audio__instrumentalness", 0.0))
        tempo = float(audio_means.get("audio__tempo", 0.0))

        if energy >= 0.65 and danceability >= 0.35:
            descriptor = "High-Energy"
        elif energy >= 0.65 or tempo >= 0.70:
            descriptor = "Upbeat"
        elif instrumentalness >= 0.80:
            descriptor = "Instrumental"
        elif acousticness >= 0.55 and energy <= -0.25:
            descriptor = "Acoustic & Chill"
        elif energy <= -0.45 and valence <= 0.15:
            descriptor = "Mellow & Calm"
        elif valence >= 0.55:
            descriptor = "Bright & Feel-Good"
        elif danceability >= 0.55:
            descriptor = "Groovy"
        elif energy <= -0.20:
            descriptor = "Chill"
        else:
            descriptor = "Balanced"

    if descriptor and descriptor.lower() not in primary_genre.lower():
        if descriptor == "High-Energy":
            label = f"Cluster {cluster_id + 1}: High-Energy {primary_genre}"
        elif descriptor == "Acoustic & Chill" and primary_genre.lower() == "acoustic":
            label = f"Cluster {cluster_id + 1}: Acoustic & Chill"
        else:
            label = f"Cluster {cluster_id + 1}: {primary_genre} & {descriptor}"
    else:
        label = f"Cluster {cluster_id + 1}: {primary_genre}"

    return label, top_genres


# ---------------------------------------------------------------------------
# Recommender engine
# ---------------------------------------------------------------------------
@dataclass
class RecommendationResult:
    recommendations: pd.DataFrame
    optimal_k: int
    inertia_curve: list[dict[str, float | int | None]]
    cluster_sizes: dict[int, int]
    primary_cluster_id: int
    playlist_labels: np.ndarray


class SpotifyRecommender:
    """Sub-vibe clustering & cosine similarity recommender over catalog artifacts."""

    def __init__(
        self,
        vectors: np.ndarray | pd.DataFrame,
        meta_df: pd.DataFrame,
    ) -> None:
        self.vectors = np.asarray(vectors, dtype=np.float64)
        self.meta_df = meta_df.reset_index(drop=True).copy()

        if len(self.vectors) != len(self.meta_df):
            raise ValueError(
                f"Vector count ({len(self.vectors)}) does not match metadata count ({len(self.meta_df)})."
            )

        # Precompute normalized lookups for fast filtering during recommendation
        self._track_ids: list[str] = [str(tid) for tid in self.meta_df["track_id"]]
        self._title_artist_keys: list[tuple[str, str]] = [
            (str(t).strip().lower(), str(a).strip().lower())
            for t, a in zip(self.meta_df["clean_title"], self.meta_df["clean_artist"])
        ]
        self._id_to_idx: dict[str, int] = {
            tid: i for i, tid in enumerate(self._track_ids)
        }
        self._genre_sets: list[set[str]] = [
            _parse_genres(g) for g in self.meta_df["track_genre"]
        ]
        self._artist_sets: list[set[str]] = [
            _parse_artists(a) for a in self.meta_df["artists"]
        ]
        self._popularities: np.ndarray = pd.to_numeric(
            self.meta_df["popularity"], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.float64)

    @classmethod
    def from_artifacts(
        cls,
        vectors_path: Path | str = DEFAULT_VECTORS_PATH,
        meta_path: Path | str = DEFAULT_META_PATH,
    ) -> "SpotifyRecommender":
        vectors_df = pd.read_parquet(vectors_path)
        meta_df = pd.read_parquet(meta_path)
        return cls(vectors_df.to_numpy(dtype=np.float32), meta_df)

    def _resolve_playlist_indices(self, track_ids: Iterable[str]) -> list[int]:
        indices: list[int] = []
        seen: set[int] = set()
        for tid in track_ids:
            idx = self._id_to_idx.get(str(tid))
            if idx is not None and idx not in seen:
                indices.append(idx)
                seen.add(idx)
        return indices

    def recommend(
        self,
        playlist_track_ids: Iterable[str],
        top_k: int = 10,
        serendipity: bool = True,
        min_rel_drop: float = ELBOW_MIN_REL_DROP,
        random_state: int = 42,
    ) -> RecommendationResult:
        """Cluster the input playlist into sub-vibes and return top_k recommendations."""
        playlist_indices = self._resolve_playlist_indices(playlist_track_ids)
        if not playlist_indices:
            raise ValueError("None of the input playlist track_ids were found in the catalog.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        playlist_vecs = self.vectors[playlist_indices]
        playlist_meta = self.meta_df.iloc[playlist_indices]

        # Build strict exclusion sets (track_id AND (clean_title, clean_artist))
        excluded_ids: set[str] = {str(t) for t in playlist_meta["track_id"]}
        excluded_title_artist: set[tuple[str, str]] = {
            (str(t).strip().lower(), str(a).strip().lower())
            for t, a in zip(playlist_meta["clean_title"], playlist_meta["clean_artist"])
        }
        input_genres: set[str] = set()
        for idx in playlist_indices:
            input_genres.update(self._genre_sets[idx])

        # 1. Pure-NumPy K-Means++ with automatic Elbow selection
        kmeans, inertia_curve = select_optimal_kmeans(
            playlist_vecs,
            min_rel_drop=min_rel_drop,
            random_state=random_state,
        )
        assert kmeans.centroids_ is not None and kmeans.labels_ is not None

        labels = kmeans.labels_
        cluster_sizes = {
            int(cid): int(np.sum(labels == cid))
            for cid in range(kmeans.n_clusters)
        }
        # Primary cluster = largest cluster (tie-break by smallest cluster_id)
        primary_cluster_id = max(
            cluster_sizes.keys(),
            key=lambda cid: (cluster_sizes[cid], -cid),
        )

        # 2. Vectorized cosine similarity between catalog and each cluster centroid
        # Shape: (n_clusters, n_catalog)
        sim_matrix = cosine_similarity(kmeans.centroids_, self.vectors)

        # Reserve 1 slot for serendipity when requested and top_k >= 2
        use_serendipity = bool(serendipity and top_k >= 2)
        n_serendipity = 1 if use_serendipity else 0
        n_regular = top_k - n_serendipity

        slot_allocation = _allocate_slots(cluster_sizes, n_regular)

        # Helper to check strict exclusion & max 1 song per artist
        chosen_indices: set[int] = set()
        used_artists: set[str] = set()

        def _is_eligible(idx: int) -> bool:
            if idx in chosen_indices:
                return False
            if self._track_ids[idx] in excluded_ids:
                return False
            if self._title_artist_keys[idx] in excluded_title_artist:
                return False
            cand_artists = self._artist_sets[idx]
            if cand_artists and not cand_artists.isdisjoint(used_artists):
                return False
            return True

        def _make_record(idx: int, cid: int, score: float, is_serendipity: bool) -> dict:
            row = self.meta_df.iloc[idx]
            return {
                "track_id": str(row["track_id"]),
                "track_name": str(row["track_name"]),
                "artists": str(row["artists"]),
                "track_genre": str(row["track_genre"]),
                "similarity_score": round(float(score), 6),
                "cluster_id": int(cid),
                "is_serendipity": bool(is_serendipity),
            }

        def _pick_from_cluster(cid: int, needed: int, sorted_orders: dict[int, np.ndarray]) -> list[dict]:
            picks: list[dict] = []
            order = sorted_orders[cid]
            sims = sim_matrix[cid]
            for idx in order:
                idx_int = int(idx)
                if not _is_eligible(idx_int):
                    continue
                chosen_indices.add(idx_int)
                used_artists.update(self._artist_sets[idx_int])
                picks.append(_make_record(idx_int, cid, float(sims[idx_int]), is_serendipity=False))
                if len(picks) >= needed:
                    break
            return picks

        # Pre-sort candidate indices descending by similarity per cluster
        sorted_orders = {
            cid: np.argsort(-sim_matrix[cid])
            for cid in range(kmeans.n_clusters)
        }

        recommendations: list[dict] = []
        # Allocate regular slots across clusters (ordered by largest cluster first)
        for cid in sorted(cluster_sizes.keys(), key=lambda c: (-cluster_sizes[c], c)):
            n_slots = slot_allocation[cid]
            if n_slots > 0:
                recommendations.extend(_pick_from_cluster(cid, n_slots, sorted_orders))

        # 3. Anti-fatigue cross-genre serendipity slot
        serendipity_pick: dict | None = None
        if use_serendipity:
            primary_sims = sim_matrix[primary_cluster_id]
            band_midpoint = 0.5 * (SERENDIPITY_MIN_SIM + SERENDIPITY_MAX_SIM)

            in_band_candidates: list[int] = []
            fallback_cross_genre: list[int] = []

            for idx in range(len(self.meta_df)):
                if not self._genre_sets[idx].isdisjoint(input_genres):
                    continue
                if not _is_eligible(idx):
                    continue
                sim_val = float(primary_sims[idx])
                if SERENDIPITY_MIN_SIM <= sim_val <= SERENDIPITY_MAX_SIM:
                    in_band_candidates.append(idx)
                else:
                    fallback_cross_genre.append(idx)

            chosen_s_idx: int | None = None
            if in_band_candidates:
                # Pick highest-quality (popularity) track in the moderate similarity band
                chosen_s_idx = max(
                    in_band_candidates,
                    key=lambda idx: (
                        self._popularities[idx],
                        -abs(float(primary_sims[idx]) - band_midpoint),
                    ),
                )
            elif fallback_cross_genre:
                # Graceful fallback for tiny/synthetic catalogs
                chosen_s_idx = max(
                    fallback_cross_genre,
                    key=lambda idx: (
                        -abs(float(primary_sims[idx]) - band_midpoint),
                        self._popularities[idx],
                    ),
                )

            if chosen_s_idx is not None:
                chosen_indices.add(chosen_s_idx)
                used_artists.update(self._artist_sets[chosen_s_idx])
                serendipity_pick = _make_record(
                    chosen_s_idx,
                    primary_cluster_id,
                    float(primary_sims[chosen_s_idx]),
                    is_serendipity=True,
                )

        if serendipity_pick is not None:
            recommendations.append(serendipity_pick)

        # Backfill any unfilled slots from the primary cluster if needed
        if len(recommendations) < top_k:
            shortfall = top_k - len(recommendations)
            recommendations.extend(_pick_from_cluster(primary_cluster_id, shortfall, sorted_orders))

        recs_df = pd.DataFrame(recommendations, columns=OUTPUT_COLS)
        return RecommendationResult(
            recommendations=recs_df,
            optimal_k=kmeans.n_clusters,
            inertia_curve=inertia_curve,
            cluster_sizes=cluster_sizes,
            primary_cluster_id=primary_cluster_id,
            playlist_labels=labels,
        )


# ---------------------------------------------------------------------------
# CLI quick-test
# ---------------------------------------------------------------------------
def _pick_mixed_sample_playlist(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Select a reproducible 12-song mixed-genre playlist across 3 distinct vibes."""
    vibe_groups = [
        ("acoustic", 4),
        ("edm", 4),
        ("classical", 4),
    ]
    selected_parts: list[pd.DataFrame] = []
    used_ids: set[str] = set()

    for genre, count in vibe_groups:
        mask = (
            meta_df["track_genre"]
            .astype(str)
            .str.lower()
            .apply(lambda g: genre in _parse_genres(g))
            & (~meta_df["track_id"].isin(used_ids))
        )
        subset = meta_df[mask].sort_values("popularity", ascending=False).head(count)
        used_ids.update(subset["track_id"].astype(str))
        selected_parts.append(subset)

    return pd.concat(selected_parts, ignore_index=True)


def main() -> None:
    recommender = SpotifyRecommender.from_artifacts()
    sample_playlist = _pick_mixed_sample_playlist(recommender.meta_df)
    track_ids = sample_playlist["track_id"].tolist()

    result = recommender.recommend(track_ids, top_k=10, serendipity=True)

    print("=" * 80)
    print("SPOTIFY ADAPTIVE RECOMMENDER - PHASE 2 CLI QUICK-TEST")
    print("=" * 80)
    print(f"Chosen k: {result.optimal_k} | Cluster sizes: {result.cluster_sizes} | Primary cluster: {result.primary_cluster_id}")
    print("\nElbow Inertia Curve:")
    for point in result.inertia_curve:
        drop_str = "   -" if point["rel_drop"] is None else f"{point['rel_drop']*100:5.1f}%"
        marker = "  <-- SELECTED" if point["k"] == result.optimal_k else ""
        print(f"  k={point['k']}  inertia={point['inertia']:10.2f}  rel_drop={drop_str}{marker}")

    print("\nInput Playlist (12 mixed-genre tracks):")
    for i, row in sample_playlist.iterrows():
        cid = int(result.playlist_labels[i])
        print(
            f"  {i+1:2d}. [C{cid}] {row['track_name'][:34]:<34} | {row['artists'][:24]:<24} | {row['track_genre'][:18]}"
        )

    print("\nTop 10 Recommendations:")
    for i, row in result.recommendations.iterrows():
        tag = " [SERENDIPITY]" if row["is_serendipity"] else ""
        print(
            f"  {i+1:2d}. [C{row['cluster_id']}] {row['track_name'][:32]:<32} | "
            f"{row['artists'][:22]:<22} | {row['track_genre'][:16]:<16} | "
            f"sim={row['similarity_score']:.3f}{tag}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
