"""Unit tests for Item-KNN cosine baseline (ml/item_knn.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.item_knn import (
    compute_item_cosine_similarity,
    fit_item_knn,
    score_item_knn_user,
)
from ml.model import rank_candidates


def test_manual_cosine_similarity_zero_norm_and_zero_diagonal() -> None:
    """Verify exact manual cosine similarity, zero-norm item handling, and zero diagonal."""
    # 4 users x 4 items:
    # Item 0 (ID 10): [1, 1, 0, 0] -> norm sqrt(2)
    # Item 1 (ID 20): [1, 0, 1, 0] -> norm sqrt(2), C[0,1]=1 -> sim = 1/2 = 0.5
    # Item 2 (ID 30): [1, 1, 1, 0] -> norm sqrt(3), C[0,2]=2 -> sim = 2/sqrt(6)
    # Item 3 (ID 40): [0, 0, 0, 0] -> zero norm -> all similarities 0.0
    X = np.array(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    S = compute_item_cosine_similarity(X)

    assert S.dtype == np.float64
    assert S.shape == (4, 4)
    assert np.all(np.diag(S) == 0.0)
    assert np.all(np.isfinite(S))

    assert math.isclose(S[0, 1], 0.5, abs_tol=1e-12)
    assert math.isclose(S[1, 0], 0.5, abs_tol=1e-12)
    assert math.isclose(S[0, 2], 2.0 / math.sqrt(6.0), abs_tol=1e-12)
    assert math.isclose(S[1, 2], 2.0 / math.sqrt(6.0), abs_tol=1e-12)

    # Zero-norm item 3 must have strictly zero similarity with all items
    assert np.all(S[:, 3] == 0.0)
    assert np.all(S[3, :] == 0.0)


def test_neighbor_selection_deterministic_tie_break_and_matrix_orientation() -> None:
    """Verify top-N column-oriented neighbor selection, canonical ID tie-break, and scoring."""
    # Target item 3 (ID 400) co-occurs equally (sim = 1/sqrt(2)) with items 0, 1, 2.
    # Give non-monotonic canonical IDs [300, 100, 200, 400] to test canonical ID tie-breaking!
    # With neighbor_count = 2, target item 3 (col 3) MUST retain ID 100 (idx 1) and ID 200 (idx 2),
    # and drop ID 300 (idx 0).
    X = np.array(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    item_ids = np.array([300, 100, 200, 400], dtype=np.int64)

    W = fit_item_knn(X, item_ids=item_ids, neighbor_count=2)
    assert np.all(np.diag(W) == 0.0)
    assert np.all(np.isfinite(W))

    expected_sim = 1.0 / math.sqrt(3.0)
    # Column 3 (target item ID 400): idx 1 (ID 100) and idx 2 (ID 200) selected; idx 0 (ID 300) dropped
    assert math.isclose(W[0, 3], 0.0, abs_tol=1e-12)
    assert math.isclose(W[1, 3], expected_sim, abs_tol=1e-12)
    assert math.isclose(W[2, 3], expected_sim, abs_tol=1e-12)
    assert math.isclose(W[3, 3], 0.0, abs_tol=1e-12)

    # Verify matrix orientation: user liking idx 1 and idx 2 gets score 2 * expected_sim for target idx 3,
    # whereas user liking only idx 0 gets score 0.0 for target idx 3 (because idx 0 was pruned from col 3).
    user_a = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    scores_a = score_item_knn_user(user_a, W)
    assert math.isclose(scores_a[3], 2.0 * expected_sim, abs_tol=1e-12)

    user_b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    scores_b = score_item_knn_user(user_b, W)
    assert math.isclose(scores_b[3], 0.0, abs_tol=1e-12)


def test_unseen_filtering_and_all_zero_score_deterministic_tie_break() -> None:
    """Verify seen items (including low-rated) are masked and all-zero scores break ties by canonical ID."""
    # User liked item 0 (isolated, zero overlap with items 1, 2, 3) and gave low rating to item 2.
    X = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    item_ids = np.array([10, 50, 20, 30], dtype=np.int64)
    W = fit_item_knn(X, item_ids=item_ids, neighbor_count=40)

    user_x = X[0]
    seen_mask = np.array([True, False, True, False], dtype=bool)  # item 0 (liked) and item 2 (low-rated) seen
    scores = score_item_knn_user(user_x, W)
    assert np.all(np.isfinite(scores))
    assert np.all(scores[~seen_mask] == 0.0)

    ranked_idx = rank_candidates(scores, seen_mask, item_ids, top_k=5)
    ranked_ids = [int(item_ids[i]) for i in ranked_idx]
    # Only unseen items are ID 30 (idx 3) and ID 50 (idx 1); tied at 0.0 -> sorted by ID ascending: [30, 50]
    assert ranked_ids == [30, 50]


def test_item_knn_invalid_inputs_raise() -> None:
    """Verify invalid neighbor_count or mismatched item_ids raise ValueError."""
    X = np.eye(3, dtype=np.float64)
    ids = np.array([1, 2, 3], dtype=np.int64)
    with pytest.raises(ValueError):
        fit_item_knn(X, ids, neighbor_count=0)
    with pytest.raises(ValueError):
        fit_item_knn(X, np.array([1, 2], dtype=np.int64), neighbor_count=2)
