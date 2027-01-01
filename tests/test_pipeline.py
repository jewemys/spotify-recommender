"""Unit and integration tests for Phase 1 feature pipeline (src/pipeline.py)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    BINARY_COLS,
    CONTINUOUS_AUDIO_COLS,
    GENRE_WEIGHT,
    META_COLS,
    run_pipeline,
)


def _make_sample_df() -> pd.DataFrame:
    """Create a synthetic dataset exercising every cleaning and dedup rule."""
    rows = [
        # Duplicate song: low popularity=0 row should lose to popularity=80 row; genres merged
        {
            "Unnamed: 0": 0,
            "track_id": "dup_low",
            "artists": "Artist One",
            "album_name": "Album A",
            "track_name": "Song Alpha",
            "popularity": 0,
            "duration_ms": 200000,
            "explicit": False,
            "danceability": 0.5,
            "energy": 0.6,
            "key": 1,
            "loudness": -7.0,
            "mode": 0,
            "speechiness": 0.05,
            "acousticness": 0.2,
            "instrumentalness": 0.0,
            "liveness": 0.1,
            "valence": 0.4,
            "tempo": 120.0,
            "time_signature": 4,
            "track_genre": "indie",
        },
        {
            "Unnamed: 0": 1,
            "track_id": "dup_high",
            "artists": "  artist one  ",
            "album_name": "Album A Deluxe",
            "track_name": "  SONG ALPHA ",
            "popularity": 80,
            "duration_ms": 205000,
            "explicit": True,
            "danceability": 0.8,
            "energy": 0.9,
            "key": 5,
            "loudness": -4.0,
            "mode": 1,
            "speechiness": 0.10,
            "acousticness": 0.05,
            "instrumentalness": 0.01,
            "liveness": 0.2,
            "valence": 0.7,
            "tempo": 128.0,
            "time_signature": 4,
            "track_genre": "pop",
        },
        # Valid unique row with 2 missing audio features (allowed)
        {
            "Unnamed: 0": 2,
            "track_id": "t_ok_missing2",
            "artists": "Artist Two",
            "album_name": "Album B",
            "track_name": "Song Beta",
            "popularity": 50,
            "duration_ms": 180000,
            "explicit": False,
            "danceability": np.nan,
            "energy": np.nan,
            "key": 0,
            "loudness": -10.0,
            "mode": 0,
            "speechiness": 0.04,
            "acousticness": 0.8,
            "instrumentalness": 0.3,
            "liveness": 0.12,
            "valence": 0.3,
            "tempo": 90.0,
            "time_signature": 3,
            "track_genre": "acoustic",
        },
        # Valid unique row
        {
            "Unnamed: 0": 3,
            "track_id": "t_gamma",
            "artists": "Artist Three",
            "album_name": "Album C",
            "track_name": "Song Gamma",
            "popularity": 65,
            "duration_ms": 240000,
            "explicit": True,
            "danceability": 0.3,
            "energy": 0.2,
            "key": 11,
            "loudness": -15.0,
            "mode": 1,
            "speechiness": 0.03,
            "acousticness": 0.9,
            "instrumentalness": 0.8,
            "liveness": 0.08,
            "valence": 0.15,
            "tempo": 75.0,
            "time_signature": 4,
            "track_genre": "ambient",
        },
        # Row missing >2 audio features (must be dropped)
        {
            "Unnamed: 0": 4,
            "track_id": "t_bad_audio",
            "artists": "Artist Four",
            "album_name": "Album D",
            "track_name": "Song Delta",
            "popularity": 40,
            "duration_ms": 190000,
            "explicit": False,
            "danceability": np.nan,
            "energy": np.nan,
            "key": 2,
            "loudness": np.nan,
            "mode": 1,
            "speechiness": 0.05,
            "acousticness": 0.5,
            "instrumentalness": 0.0,
            "liveness": 0.1,
            "valence": 0.5,
            "tempo": 110.0,
            "time_signature": 4,
            "track_genre": "rock",
        },
        # Row missing track_name (must be dropped)
        {
            "Unnamed: 0": 5,
            "track_id": "t_missing_name",
            "artists": "Artist Five",
            "album_name": "Album E",
            "track_name": np.nan,
            "popularity": 70,
            "duration_ms": 210000,
            "explicit": False,
            "danceability": 0.6,
            "energy": 0.7,
            "key": 3,
            "loudness": -6.0,
            "mode": 0,
            "speechiness": 0.04,
            "acousticness": 0.1,
            "instrumentalness": 0.0,
            "liveness": 0.15,
            "valence": 0.6,
            "tempo": 118.0,
            "time_signature": 4,
            "track_genre": "pop",
        },
        # Row missing artists (must be dropped)
        {
            "Unnamed: 0": 6,
            "track_id": "t_missing_artist",
            "artists": "   ",
            "album_name": "Album F",
            "track_name": "Song Zeta",
            "popularity": 30,
            "duration_ms": 210000,
            "explicit": False,
            "danceability": 0.6,
            "energy": 0.7,
            "key": 4,
            "loudness": -6.0,
            "mode": 1,
            "speechiness": 0.04,
            "acousticness": 0.1,
            "instrumentalness": 0.0,
            "liveness": 0.15,
            "valence": 0.6,
            "tempo": 118.0,
            "time_signature": 4,
            "track_genre": "jazz",
        },
    ]
    return pd.DataFrame(rows)


def test_pipeline_cleaning_dedup_and_artifacts(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    artifacts_dir = tmp_path / "artifacts"
    _make_sample_df().to_csv(csv_path, index=False)

    vectors_df, meta_df, pipeline, audit = run_pipeline(
        input_csv=csv_path,
        artifacts_dir=artifacts_dir,
        verbose=False,
    )

    # Audit counts
    assert audit.initial_rows == 7
    assert audit.dropped_missing_identity == 2
    assert audit.dropped_missing_audio == 1
    assert audit.duplicates_removed == 1
    assert audit.pop_zero_duplicates_removed == 1
    assert audit.final_rows == 3
    assert audit.total_nans == 0

    # Artifacts exist
    assert (artifacts_dir / "track_vectors.parquet").exists()
    assert (artifacts_dir / "tracks_meta.parquet").exists()
    assert (artifacts_dir / "feature_pipeline.joblib").exists()

    # Load persisted artifacts and verify types/shapes
    loaded_vectors = pd.read_parquet(artifacts_dir / "track_vectors.parquet")
    loaded_meta = pd.read_parquet(artifacts_dir / "tracks_meta.parquet")
    loaded_pipeline = joblib.load(artifacts_dir / "feature_pipeline.joblib")

    assert loaded_vectors.shape == vectors_df.shape
    assert all(dtype == np.float32 for dtype in loaded_vectors.dtypes)
    assert int(loaded_vectors.isna().sum().sum()) == 0
    assert list(loaded_meta.columns) == META_COLS
    assert "Unnamed: 0" not in loaded_meta.columns

    # Deduplication kept higher popularity row and merged genres
    alpha_row = loaded_meta.loc[loaded_meta["clean_title"] == "song alpha"].iloc[0]
    assert alpha_row["track_id"] == "dup_high"
    assert alpha_row["popularity"] == 80
    assert alpha_row["track_genre"] == "indie, pop"
    assert alpha_row["clean_artist"] == "artist one"

    # Standardized audio features: mean ≈ 0, std ≈ 1
    for col in CONTINUOUS_AUDIO_COLS:
        series = loaded_vectors[f"audio__{col}"]
        assert np.isclose(series.mean(), 0.0, atol=1e-5)
        assert np.isclose(series.std(ddof=0), 1.0, atol=1e-5)

    # Binary columns strictly 0 or 1 (not standardized)
    for col in BINARY_COLS:
        unique_vals = set(loaded_vectors[f"binary__{col}"].unique())
        assert unique_vals.issubset({0.0, 1.0})

    # Genre one-hot columns are scaled by 0.3
    genre_cols = [c for c in loaded_vectors.columns if c.startswith("genre__")]
    assert len(genre_cols) > 0
    genre_vals = {round(float(v), 6) for v in loaded_vectors[genre_cols].to_numpy().ravel()}
    assert genre_vals == {0.0, round(GENRE_WEIGHT, 6)}

    # Unknown category handling via loaded joblib pipeline (no error, zero vector for unseen genre)
    unseen_row = _make_sample_df().iloc[[1]].copy()
    unseen_row["track_genre"] = "completely_unknown_genre"
    unseen_row["key"] = 99
    transformed = loaded_pipeline.transform(unseen_row)
    assert transformed.shape[1] == loaded_vectors.shape[1]
    assert not np.isnan(transformed).any()
    assert loaded_pipeline is not None


def test_real_artifacts_if_present() -> None:
    """Validate artifacts generated from data/spotify_tracks.csv when present."""
    vectors_path = Path("artifacts/track_vectors.parquet")
    meta_path = Path("artifacts/tracks_meta.parquet")
    pipeline_path = Path("artifacts/feature_pipeline.joblib")
    if not (vectors_path.exists() and meta_path.exists() and pipeline_path.exists()):
        pytest.skip("Real artifacts not yet generated.")

    vectors_df = pd.read_parquet(vectors_path)
    meta_df = pd.read_parquet(meta_path)
    pipeline = joblib.load(pipeline_path)

    assert len(vectors_df) == len(meta_df)
    assert len(meta_df) > 0
    assert list(meta_df.columns) == META_COLS
    assert all(dtype == np.float32 for dtype in vectors_df.dtypes)
    assert int(vectors_df.isna().sum().sum()) == 0
    assert meta_df.duplicated(subset=["clean_title", "clean_artist"]).sum() == 0
    assert int((meta_df["popularity"] == 0).sum()) > 0

    for col in CONTINUOUS_AUDIO_COLS:
        series = vectors_df[f"audio__{col}"]
        assert np.isclose(series.mean(), 0.0, atol=1e-4)
        assert np.isclose(series.std(ddof=0), 1.0, atol=1e-4)

    for col in BINARY_COLS:
        assert set(vectors_df[f"binary__{col}"].unique()).issubset({0.0, 1.0})

    genre_cols = [c for c in vectors_df.columns if c.startswith("genre__")]
    assert len(genre_cols) > 0
    assert np.isclose(vectors_df[genre_cols].to_numpy().max(), GENRE_WEIGHT, atol=1e-6)
    assert pipeline is not None
