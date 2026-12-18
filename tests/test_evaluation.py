"""Unit tests for Stage C: manual metric verification, 5-fold partition invariants, and anti-leakage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.data import clean_and_deduplicate
from ml.evaluate import (
    compute_ranking_metrics,
    create_stratified_user_folds,
    evaluate_5fold,
)


def test_metrics_manual_example_k10() -> None:
    """Manual example from specification: K=10, 3 test positives, 2 hits at positions 1 and 3."""
    # Positions 1..10: movie IDs 101..110; positives are {101, 103, 999}
    recommended = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    test_positives = {101, 103, 999}

    m = compute_ranking_metrics(recommended, test_positives, k=10)
    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)  # 1.0 + 0.5 = 1.5
    expected_idcg = 1.0 + (1.0 / math.log2(3)) + 0.5
    expected_ndcg = expected_dcg / expected_idcg

    assert m.hits == 2
    assert np.isclose(m.precision, 0.2, atol=1e-12)
    assert np.isclose(m.recall, 2.0 / 3.0, atol=1e-12)
    assert np.isclose(m.hit_rate, 1.0, atol=1e-12)
    assert np.isclose(m.ndcg, expected_ndcg, atol=1e-12)


def test_metrics_zero_hits_no_positives_and_more_than_10_positives() -> None:
    """Test zero hits, empty test positives error, and >10 test positives (IDCG capped at min(10, r))."""
    recommended = list(range(1, 11))

    # Zero hits
    m_zero = compute_ranking_metrics(recommended, {100, 200}, k=10)
    assert m_zero.hits == 0
    assert m_zero.precision == 0.0
    assert m_zero.recall == 0.0
    assert m_zero.hit_rate == 0.0
    assert m_zero.ndcg == 0.0

    # No test positives -> must raise ValueError (excluded from metrics)
    with pytest.raises(ValueError):
        compute_ranking_metrics(recommended, set(), k=10)

    # 15 test positives, all top-10 recommendations are relevant -> IDCG uses min(10, 15)=10
    test_pos_15 = set(range(1, 16))
    m_many = compute_ranking_metrics(recommended, test_pos_15, k=10)
    assert m_many.hits == 10
    assert np.isclose(m_many.precision, 1.0, atol=1e-12)
    assert np.isclose(m_many.recall, 10.0 / 15.0, atol=1e-12)
    assert np.isclose(m_many.hit_rate, 1.0, atol=1e-12)
    assert np.isclose(m_many.ndcg, 1.0, atol=1e-12)


def test_5fold_partition_anti_leakage_and_held_out_eligibility() -> None:
    """Verify train/test disjointness, exact union, identical candidate mask, and held-out candidate eligibility."""
    raw_items = [
        {
            "item_id": i,
            "raw_title": f"Movie {i} (1995)",
            "release_date": "01-Jan-1995",
            "imdb_url": "",
            "genres": ["Drama"],
        }
        for i in range(1, 21)
    ]
    # 6 users, each rating 12 movies (mix of positive 4-5 and negative 1-3)
    raw_ratings: list[tuple[int, int, int, int]] = []
    for u in range(1, 7):
        for m in range(1, 13):
            rating = 5 if m <= 8 else 2
            raw_ratings.append((u, ((m + u) % 20) + 1, rating, 1000 + m))
    # User 7 has ONLY negative ratings (should be excluded in all folds)
    for m in range(1, 6):
        raw_ratings.append((7, m, 2, 2000 + m))

    ds = clean_and_deduplicate(raw_items, raw_ratings, ["unknown", "Drama"])
    folds = create_stratified_user_folds(ds.ratings, n_folds=5, seed=42)

    assert len(folds) == 5
    all_pairs = [(r.user_id, r.movie_id) for f in folds for r in f]
    assert len(all_pairs) == len(ds.ratings)
    assert len(set(all_pairs)) == len(ds.ratings)

    # Run full 5-fold evaluation (internally asserts disjointness, held-out non-masking, and identical masks)
    res = evaluate_5fold(ds, lambda_reg=10.0, n_folds=5, seed=42, k=10)
    summary = res["summary"]
    assert len(summary["folds"]) == 5
    # User 7 has zero positives, so must be excluded in every fold (at least 1 excluded user per fold)
    for fold_info in summary["folds"]:
        assert fold_info["excluded_users"] >= 1
        assert fold_info["evaluated_users"] + fold_info["excluded_users"] == 7
        assert fold_info["train_ratings"] + fold_info["test_ratings"] == len(ds.ratings)
    # Verify EASE achieved > 0 hits (proving held-out test positives were eligible candidates!)
    assert summary["models"]["ease"]["hit_rate_at_10"]["mean"] > 0.0
