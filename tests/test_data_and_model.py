"""Unit tests for Stage B: MovieLens preprocessing, deduplication, EASE math, explanations, and artifact integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.artifacts import ArtifactValidationError, load_artifacts, save_artifacts
from ml.data import clean_and_deduplicate
from ml.model import (
    explain_recommendation,
    fit_ease,
    fit_most_popular,
    rank_candidates,
    recommend_for_user,
)


def _sample_genres() -> list[str]:
    return ["unknown", "Action", "Drama", "Thriller"]


def test_deduplication_latest_timestamp_tie_break_and_different_years() -> None:
    """Verify unknown removal, latest timestamp rule, tie-break smallest original ID, and distinct years."""
    raw_items = [
        {"item_id": 267, "raw_title": "unknown", "release_date": "", "imdb_url": "", "genres": []},
        {"item_id": 10, "raw_title": "Cape Fear (1991)", "release_date": "01-Jan-1991", "imdb_url": "", "genres": ["Thriller"]},
        {"item_id": 20, "raw_title": "Cape Fear (1962)", "release_date": "01-Jan-1962", "imdb_url": "", "genres": ["Thriller"]},
        {"item_id": 50, "raw_title": "Chasing Amy (1997)", "release_date": "01-Jan-1997", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 99, "raw_title": "Chasing Amy (1997)", "release_date": "01-Jan-1997", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 300, "raw_title": "Rock, The (1996)", "release_date": "07-Jun-1996", "imdb_url": "", "genres": ["Action"]},
    ]
    raw_ratings = [
        # Unknown movie rating -> must be dropped
        (1, 267, 5, 1000),
        # Duplicate (user 1, Chasing Amy 1997): newer timestamp (2000) on ID 99 wins over older (1000) on ID 50
        (1, 50, 2, 1000),
        (1, 99, 5, 2000),
        # Duplicate (user 2, Chasing Amy 1997): equal timestamp (3000) -> smaller original_item_id (50) wins over (99)
        (2, 99, 1, 3000),
        (2, 50, 4, 3000),
        # Same title, different years -> must stay separate
        (1, 10, 4, 1500),
        (1, 20, 3, 1600),
        # Non-contiguous ID 300
        (2, 300, 5, 3500),
    ]

    ds = clean_and_deduplicate(raw_items, raw_ratings, _sample_genres())

    assert ds.stats.raw_ratings == 8
    assert ds.stats.unknown_ratings_removed == 1
    assert ds.stats.after_unknown_removed_ratings == 7
    assert ds.stats.clean_ratings == 5
    assert ds.stats.clean_items == 4
    assert 267 not in ds.movies
    # Cape Fear 1991 (10) and Cape Fear 1962 (20) stay distinct
    assert 10 in ds.movies and 20 in ds.movies
    assert ds.movies[10].year == 1991
    assert ds.movies[20].year == 1962
    # Chasing Amy merged to canonical ID 50
    assert 50 in ds.movies and 99 not in ds.movies
    assert ds.original_to_canonical_id[99] == 50
    assert ds.movies[300].title == "The Rock"
    assert ds.movies[300].raw_title == "Rock, The (1996)"

    by_pair = {(r.user_id, r.movie_id): r for r in ds.ratings}
    # User 1 kept rating=5 (timestamp 2000)
    assert by_pair[(1, 50)].rating == 5
    assert by_pair[(1, 50)].timestamp == 2000
    # User 2 tie at timestamp 3000 kept smaller original_item_id=50 (rating=4)
    assert by_pair[(2, 50)].rating == 4
    assert by_pair[(2, 50)].original_item_id == 50


def test_low_rating_excluded_from_X_but_masked_in_seen_and_non_contiguous_ids() -> None:
    """User rating A=1 and B=5 has only B in X, yet both A and B are masked out of candidates."""
    raw_items = [
        {"item_id": 101, "raw_title": "Alpha (1990)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 505, "raw_title": "Beta (1991)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 909, "raw_title": "Gamma (1992)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
    ]
    raw_ratings = [
        # User 7 rates Alpha=1 (negative) and Beta=5 (positive)
        (7, 101, 1, 100),
        (7, 505, 5, 200),
        # User 8 co-likes Beta and Gamma
        (8, 505, 5, 100),
        (8, 909, 5, 200),
        # User 9 co-likes Alpha and Beta
        (9, 101, 5, 100),
        (9, 505, 4, 200),
    ]
    ds = clean_and_deduplicate(raw_items, raw_ratings, _sample_genres())

    u7 = ds.user_id_to_idx[7]
    i_alpha = ds.item_id_to_idx[101]
    i_beta = ds.item_id_to_idx[505]
    i_gamma = ds.item_id_to_idx[909]

    # Non-contiguous item_id check
    assert list(ds.item_ids) == [101, 505, 909]
    assert ds.X[u7, i_alpha] == 0.0
    assert ds.X[u7, i_beta] == 1.0
    assert ds.seen[u7, i_alpha]
    assert ds.seen[u7, i_beta]
    assert not ds.seen[u7, i_gamma]

    B = fit_ease(ds.X, reg=10.0)
    pop = fit_most_popular(ds.X)
    rec = recommend_for_user(
        user_id=7,
        user_id_to_idx=ds.user_id_to_idx,
        item_ids=ds.item_ids,
        movies=ds.movies,
        X=ds.X,
        seen=ds.seen,
        B=B,
        popularity=pop,
        limit=10,
    )
    assert rec.source == "ease"
    assert rec.seen_count == 2
    assert rec.positive_count == 1
    assert rec.available_candidates == 1
    assert [it.movie_id for it in rec.items] == [909]
    assert rec.notice is not None and "Hanya tersedia 1 kandidat" in rec.notice


def test_ease_manual_math_zero_diagonal_tie_break_and_signed_contributions() -> None:
    """Verify exact closed-form EASE math, diag(B)=0, score tie-break, and positive+negative contribution sum."""
    # 5 users x 4 items designed so item 3 has both positive (from item 0) and negative (from item 1) weights
    X = np.array(
        [
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    reg = 2.0
    B = fit_ease(X, reg=reg)

    # Independent manual check via explicit matrix inverse
    G = X.T @ X
    P_expected = np.linalg.inv(G + reg * np.eye(4, dtype=np.float64))
    B_expected = -P_expected / np.diag(P_expected)[None, :]
    np.fill_diagonal(B_expected, 0.0)

    assert np.allclose(B, B_expected, atol=1e-12, rtol=1e-12)
    assert np.all(np.diag(B) == 0.0)

    # Check tie-breaking: identical scores sorted by canonical item_id ascending
    tie_scores = np.array([0.5, 0.5, 0.5, 0.1], dtype=np.float64)
    tie_seen = np.array([False, False, False, False], dtype=bool)
    tie_ids = np.array([300, 100, 200, 50], dtype=np.int64)
    ranked_idx = rank_candidates(tie_scores, tie_seen, tie_ids, top_k=4)
    assert list(tie_ids[ranked_idx]) == [100, 200, 300, 50]

    # Check exact signed contribution sum (both positive and negative contributions present!)
    raw_items = [
        {"item_id": 11, "raw_title": "M0 (1990)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 22, "raw_title": "M1 (1991)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 33, "raw_title": "M2 (1992)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 44, "raw_title": "M3 (1993)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
    ]
    raw_ratings = []
    id_list = [11, 22, 33, 44]
    for u_idx in range(X.shape[0]):
        for i_idx in range(X.shape[1]):
            if X[u_idx, i_idx] > 0:
                raw_ratings.append((u_idx + 1, id_list[i_idx], 5, 1000))
    ds = clean_and_deduplicate(raw_items, raw_ratings, _sample_genres())
    B_ds = fit_ease(ds.X, reg=reg)
    pop_ds = fit_most_popular(ds.X)

    # User 5 liked items 11 (idx 0) and 22 (idx 1); target item 44 (idx 3)
    expl = explain_recommendation(
        user_id=5,
        movie_id=44,
        user_id_to_idx=ds.user_id_to_idx,
        item_id_to_idx=ds.item_id_to_idx,
        item_ids=ds.item_ids,
        movies=ds.movies,
        X=ds.X,
        B=B_ds,
        popularity=pop_ds,
    )
    assert np.isclose(expl.total_signed_contribution_sum, expl.raw_score, atol=1e-12)
    assert np.isclose(
        expl.positive_contribution_sum + expl.negative_contribution_sum,
        expl.raw_score,
        atol=1e-12,
    )
    assert expl.positive_contributor_count >= 1
    assert expl.negative_contributor_count >= 1

    # Also test a target with NO positive contributors (user 3 liked 22 & 33; construct negative-only B)
    B_neg = np.array(
        [
            [0.0, -0.2, -0.1, -0.3],
            [-0.2, 0.0, -0.1, -0.4],
            [-0.1, -0.1, 0.0, -0.5],
            [-0.3, -0.4, -0.5, 0.0],
        ],
        dtype=np.float64,
    )
    expl_no_pos = explain_recommendation(
        user_id=5,
        movie_id=44,
        user_id_to_idx=ds.user_id_to_idx,
        item_id_to_idx=ds.item_id_to_idx,
        item_ids=ds.item_ids,
        movies=ds.movies,
        X=ds.X,
        B=B_neg,
        popularity=pop_ds,
    )
    assert expl_no_pos.top_positive_contributors == []
    assert "Tidak ada film" in expl_no_pos.summary_text
    assert np.isclose(expl_no_pos.total_signed_contribution_sum, expl_no_pos.raw_score, atol=1e-12)


def test_zero_positive_user_fallback_and_unknown_user_error() -> None:
    """User with only 1-3 ratings falls back to MostPopular while still filtering rated movies; unknown user fails."""
    raw_items = [
        {"item_id": 10, "raw_title": "Popular Seen (1990)", "release_date": "", "imdb_url": "", "genres": ["Action"]},
        {"item_id": 20, "raw_title": "Popular Unseen (1991)", "release_date": "", "imdb_url": "", "genres": ["Action"]},
        {"item_id": 30, "raw_title": "Less Popular (1992)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
    ]
    raw_ratings = [
        # User 1 & 2 love item 10 and item 20; User 3 loves item 10 only
        (1, 10, 5, 100),
        (1, 20, 5, 101),
        (2, 10, 4, 102),
        (2, 20, 4, 103),
        (3, 10, 5, 104),
        (3, 30, 4, 105),
        # User 99 only gave rating=2 to item 10 (0 positives!)
        (99, 10, 2, 200),
    ]
    ds = clean_and_deduplicate(raw_items, raw_ratings, _sample_genres())
    B = fit_ease(ds.X, reg=10.0)
    pop = fit_most_popular(ds.X)

    rec = recommend_for_user(
        user_id=99,
        user_id_to_idx=ds.user_id_to_idx,
        item_ids=ds.item_ids,
        movies=ds.movies,
        X=ds.X,
        seen=ds.seen,
        B=B,
        popularity=pop,
        limit=5,
    )
    assert rec.source == "most_popular"
    assert rec.source_label == "Berdasarkan popularitas"
    assert rec.seen_count == 1
    assert rec.positive_count == 0
    # Item 10 (most popular overall = 3 likes) MUST be filtered out because user 99 rated it 2!
    assert [it.movie_id for it in rec.items] == [20, 30]
    assert rec.items[0].popularity_count == 2
    assert rec.items[1].popularity_count == 1

    # Unknown user ID raises KeyError
    with pytest.raises(KeyError):
        recommend_for_user(
            user_id=9999,
            user_id_to_idx=ds.user_id_to_idx,
            item_ids=ds.item_ids,
            movies=ds.movies,
            X=ds.X,
            seen=ds.seen,
            B=B,
            popularity=pop,
            limit=5,
        )


def test_artifact_manifest_save_load_and_tamper_rejection(tmp_path: Path) -> None:
    """Saved artifacts reload cleanly and reject corrupted hashes or mismatched dimensions."""
    raw_items = [
        {"item_id": 10, "raw_title": "Alpha (1990)", "release_date": "", "imdb_url": "", "genres": ["Drama"]},
        {"item_id": 20, "raw_title": "Beta (1991)", "release_date": "", "imdb_url": "", "genres": ["Action"]},
    ]
    raw_ratings = [(1, 10, 5, 100), (1, 20, 4, 101), (2, 10, 5, 102)]
    ds = clean_and_deduplicate(raw_items, raw_ratings, _sample_genres(), input_hashes={"u.data": "abc"})
    B = fit_ease(ds.X, reg=10.0)
    pop = fit_most_popular(ds.X)

    save_artifacts(ds, B, pop, tmp_path, lambda_reg=10.0)
    loaded = load_artifacts(tmp_path)
    assert loaded.B.shape == (2, 2)
    assert list(loaded.item_ids) == [10, 20]

    # Tamper with movies_catalog.json -> must reject hash mismatch
    catalog_path = tmp_path / "movies_catalog.json"
    original_catalog = catalog_path.read_text(encoding="utf-8")
    catalog_path.write_text(original_catalog + "\n ", encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_artifacts(tmp_path)

    # Restore catalog, tamper manifest dimensions -> must reject
    catalog_path.write_text(original_catalog, encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dimensions"]["n_items"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_artifacts(tmp_path)
