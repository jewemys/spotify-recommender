"""Phase 1: Feature engineering and catalog build pipeline for spotify_tracks.csv.

Loads data/spotify_tracks.csv, cleans and deduplicates tracks (preferring higher
popularity and aggregating unique track_genre tags into metadata), fits a
leak-free ColumnTransformer, saves artifacts to artifacts/, and prints an audit
report.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
CONTINUOUS_AUDIO_COLS: list[str] = [
    "duration_ms",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

BINARY_COLS: list[str] = ["explicit", "mode"]

CATEGORICAL_MUSICAL_COLS: list[str] = ["key", "time_signature"]

GENRE_COL: list[str] = ["track_genre"]

META_COLS: list[str] = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "popularity",
    "track_genre",
    "clean_title",
    "clean_artist",
]

REQUIRED_ID_COLS: list[str] = ["track_id", "track_name", "artists"]

GENRE_WEIGHT: float = 0.3
MAX_MISSING_AUDIO_FEATURES: int = 2

DEFAULT_INPUT_CSV = Path("data/spotify_tracks.csv")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")


# ---------------------------------------------------------------------------
# Top-level picklable transformers (required for joblib serialization)
# ---------------------------------------------------------------------------
def _to_binary_int(X: Any) -> np.ndarray:
    """Cast binary columns (bool / numeric / string) strictly to 0/1 int array."""
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    result = np.zeros(arr.shape, dtype=np.float64)
    for col_idx in range(arr.shape[1]):
        col = arr[:, col_idx]
        for row_idx, val in enumerate(col):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                result[row_idx, col_idx] = 0.0
            elif isinstance(val, (bool, np.bool_)):
                result[row_idx, col_idx] = 1.0 if val else 0.0
            elif isinstance(val, str):
                lowered = val.strip().lower()
                result[row_idx, col_idx] = 1.0 if lowered in {"1", "true", "yes"} else 0.0
            else:
                result[row_idx, col_idx] = 1.0 if int(round(float(val))) != 0 else 0.0
    return result.astype(np.int64)


def _scale_genre(X: np.ndarray) -> np.ndarray:
    """Scale one-hot encoded genre matrix by GENRE_WEIGHT."""
    return X * GENRE_WEIGHT


# ---------------------------------------------------------------------------
# Audit stats container
# ---------------------------------------------------------------------------
@dataclass
class PipelineAudit:
    initial_rows: int
    dropped_missing_identity: int
    dropped_missing_audio: int
    duplicates_removed: int
    pop_zero_duplicates_removed: int
    final_pop_zero_kept: int
    final_rows: int
    feature_dim: int
    total_nans: int
    audio_means: dict[str, float]
    audio_stds: dict[str, float]


# ---------------------------------------------------------------------------
# Core pipeline steps
# ---------------------------------------------------------------------------
def load_and_clean(csv_path: Path | str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load CSV, drop Unnamed: 0, and remove rows with missing IDs or >2 audio NaNs."""
    df = pd.read_csv(csv_path)
    initial_rows = len(df)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Drop rows missing track_id, track_name, or artists (including blank strings)
    before_id = len(df)
    df = df.dropna(subset=REQUIRED_ID_COLS)
    for col in REQUIRED_ID_COLS:
        df = df[df[col].astype(str).str.strip() != ""]
    dropped_missing_identity = before_id - len(df)

    # Drop rows missing more than MAX_MISSING_AUDIO_FEATURES continuous audio features
    before_audio = len(df)
    missing_audio_count = df[CONTINUOUS_AUDIO_COLS].isna().sum(axis=1)
    df = df[missing_audio_count <= MAX_MISSING_AUDIO_FEATURES].copy()
    dropped_missing_audio = before_audio - len(df)

    stats = {
        "initial_rows": initial_rows,
        "dropped_missing_identity": dropped_missing_identity,
        "dropped_missing_audio": dropped_missing_audio,
    }
    return df, stats


def deduplicate_tracks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Deduplicate strictly on (clean_title, clean_artist), keeping highest popularity.

    Before dropping duplicates, aggregates all unique track_genre values per song
    into a sorted comma-separated string stored in tracks_meta.

    Returns:
        features_df: Deduplicated rows retaining the highest-popularity row's
            single `track_genre` (for clean OneHotEncoding).
        meta_df: Metadata DataFrame matching META_COLS, aligned row-for-row with
            features_df, where `track_genre` contains the aggregated unique genres.
        stats: Duplicate removal counts.
    """
    work = df.copy()
    work["clean_title"] = work["track_name"].astype(str).str.strip().str.lower()
    work["clean_artist"] = work["artists"].astype(str).str.strip().str.lower()

    # Coerce popularity to numeric for reliable sorting (missing -> 0)
    work["popularity"] = pd.to_numeric(work["popularity"], errors="coerce").fillna(0)

    # Aggregate unique track_genre tags per normalized (title, artist) before dedup
    genre_agg = (
        work.groupby(["clean_title", "clean_artist"], sort=False)["track_genre"]
        .apply(lambda s: ", ".join(sorted({str(g).strip() for g in s.dropna() if str(g).strip()})))
        .rename("aggregated_track_genre")
    )

    # Sort descending by popularity (stable mergesort so ties preserve deterministic order)
    work = work.sort_values(by=["popularity"], ascending=False, kind="mergesort")

    before_dedup = len(work)
    dup_mask = work.duplicated(subset=["clean_title", "clean_artist"], keep="first")
    removed_rows = work[dup_mask]
    pop_zero_duplicates_removed = int((removed_rows["popularity"] == 0).sum())
    duplicates_removed = int(dup_mask.sum())

    deduped = work.loc[~dup_mask].copy().reset_index(drop=True)

    # Merge aggregated genre tags for metadata
    agg_map = deduped[["clean_title", "clean_artist"]].merge(
        genre_agg.reset_index(),
        on=["clean_title", "clean_artist"],
        how="left",
    )["aggregated_track_genre"]

    meta_df = deduped[
        ["track_id", "track_name", "artists", "album_name", "popularity", "track_genre", "clean_title", "clean_artist"]
    ].copy()
    meta_df["track_genre"] = agg_map.fillna("").astype(str).values
    meta_df["album_name"] = meta_df["album_name"].fillna("").astype(str)
    meta_df = meta_df[META_COLS].reset_index(drop=True)

    stats = {
        "before_dedup": before_dedup,
        "duplicates_removed": duplicates_removed,
        "pop_zero_duplicates_removed": pop_zero_duplicates_removed,
    }
    return deduped, meta_df, stats


def build_feature_pipeline() -> ColumnTransformer:
    """Create the unfitted leak-free ColumnTransformer for track features."""
    continuous_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipe = Pipeline(
        [
            ("to_int", FunctionTransformer(_to_binary_int, feature_names_out="one-to-one")),
        ]
    )

    musical_cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    genre_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("weight", FunctionTransformer(_scale_genre, feature_names_out="one-to-one")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("audio", continuous_pipe, CONTINUOUS_AUDIO_COLS),
            ("binary", binary_pipe, BINARY_COLS),
            ("musical", musical_cat_pipe, CATEGORICAL_MUSICAL_COLS),
            ("genre", genre_pipe, GENRE_COL),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def format_audit_report(audit: PipelineAudit) -> str:
    """Format a clear terminal audit report."""
    lines = [
        "=" * 64,
        "SPOTIFY FEATURE PIPELINE - PHASE 1 AUDIT REPORT",
        "=" * 64,
        f"Initial rows loaded:               {audit.initial_rows:>10,}",
        f"Dropped (missing id/title/artist): {audit.dropped_missing_identity:>10,}",
        f"Dropped (>2 missing audio feats):  {audit.dropped_missing_audio:>10,}",
        f"Duplicates removed:                {audit.duplicates_removed:>10,}",
        f"  └─ popularity=0 dups removed:    {audit.pop_zero_duplicates_removed:>10,}",
        f"Final catalog size:                {audit.final_rows:>10,}",
        f"  └─ unique pop=0 songs kept:      {audit.final_pop_zero_kept:>10,}",
        f"Feature matrix shape:              ({audit.final_rows:,}, {audit.feature_dim:,})",
        f"Total NaNs in feature matrix:      {audit.total_nans:>10,}",
        "-" * 64,
        "Standardized Continuous Audio Columns (expect mean≈0, std≈1):",
        f"  {'Column':<20} {'Mean':>12} {'Std':>12}",
    ]
    for col in CONTINUOUS_AUDIO_COLS:
        lines.append(f"  {col:<20} {audit.audio_means[col]:>12.6f} {audit.audio_stds[col]:>12.6f}")
    lines.append("=" * 64)
    return "\n".join(lines)


def run_pipeline(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, ColumnTransformer, PipelineAudit]:
    """Execute the full Phase 1 pipeline and persist artifacts."""
    input_csv = Path(input_csv)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1-2. Load and clean
    cleaned_df, clean_stats = load_and_clean(input_csv)

    # 3. Deduplicate and aggregate genres for metadata
    features_df, meta_df, dedup_stats = deduplicate_tracks(cleaned_df)

    # 4. Fit & transform with leak-free ColumnTransformer
    pipeline = build_feature_pipeline()
    X_matrix = pipeline.fit_transform(features_df)
    X_f32 = np.asarray(X_matrix, dtype=np.float32)

    feature_names = [str(name) for name in pipeline.get_feature_names_out()]
    vectors_df = pd.DataFrame(X_f32, columns=feature_names)

    # 5. Save artifacts
    vectors_path = artifacts_dir / "track_vectors.parquet"
    meta_path = artifacts_dir / "tracks_meta.parquet"
    pipeline_path = artifacts_dir / "feature_pipeline.joblib"

    vectors_df.to_parquet(vectors_path, index=False)
    meta_df.to_parquet(meta_path, index=False)
    joblib.dump(pipeline, pipeline_path)

    # 6. Compute audit stats
    total_nans = int(vectors_df.isna().sum().sum())
    audio_means = {col: float(vectors_df[f"audio__{col}"].mean()) for col in CONTINUOUS_AUDIO_COLS}
    audio_stds = {col: float(vectors_df[f"audio__{col}"].std(ddof=0)) for col in CONTINUOUS_AUDIO_COLS}

    audit = PipelineAudit(
        initial_rows=clean_stats["initial_rows"],
        dropped_missing_identity=clean_stats["dropped_missing_identity"],
        dropped_missing_audio=clean_stats["dropped_missing_audio"],
        duplicates_removed=dedup_stats["duplicates_removed"],
        pop_zero_duplicates_removed=dedup_stats["pop_zero_duplicates_removed"],
        final_pop_zero_kept=int((meta_df["popularity"] == 0).sum()),
        final_rows=len(vectors_df),
        feature_dim=vectors_df.shape[1],
        total_nans=total_nans,
        audio_means=audio_means,
        audio_stds=audio_stds,
    )

    if verbose:
        print(format_audit_report(audit))
        print(f"Saved: {vectors_path}")
        print(f"Saved: {meta_path}")
        print(f"Saved: {pipeline_path}")

    return vectors_df, meta_df, pipeline, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Spotify Phase 1 feature artifacts.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to spotify_tracks.csv (default: data/spotify_tracks.csv)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory for artifacts (default: artifacts)",
    )
    args = parser.parse_args()
    run_pipeline(input_csv=args.input, artifacts_dir=args.artifacts_dir, verbose=True)


if __name__ == "__main__":
    # Import via canonical module path so joblib pickles callables as
    # `src.pipeline.*` rather than `__main__.*`.
    from src.pipeline import main as _canonical_main

    _canonical_main()
