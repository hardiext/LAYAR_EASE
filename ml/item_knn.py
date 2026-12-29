"""Item-KNN collaborative filtering baseline using cosine similarity on binary positive interactions.

Matrix orientation and mathematical definition:
- Input X has shape (n_users, n_items), float64, binary (1.0 for rating >= 4, 0.0 otherwise).
- Co-occurrence matrix C = X.T @ X has shape (n_items, n_items), float64.
- Cosine similarity S[i, j] = C[i, j] / sqrt(C[i, i] * C[j, j]) for nonzero denominator, else 0.0.
- Diagonal of S is set strictly to 0.0 so an item cannot be its own neighbor.
- Neighbor-pruned weight matrix W has shape (n_items, n_items), float64:
  column j (W[:, j]) retains up to `neighbor_count` (default 40) neighbors i with strictly
  positive similarity (S[i, j] > 0.0), ranked by similarity descending and canonical
  item_ids[i] ascending on ties.
- User scoring: scores = X_user @ W, so for each target item j:
      scores[j] = sum_{i in pos(u)} X_user[i] * W[i, j]
  which is the weighted sum of similarities between target item j and its top-K neighbors
  present in the active user's positive training history.
- Cold-start fallback (zero positive training interactions): callers use MostPopular,
  matching EASE's cold-start policy.
- Zero-score behavior (positive training history exists, but all eligible unseen candidates
  score 0.0): scores remain finite 0.0 and `rank_candidates` orders unseen items
  deterministically by ascending canonical movie_id without silently substituting MostPopular.
"""

from __future__ import annotations

import numpy as np

ITEM_KNN_DEFAULT_NEIGHBORS: int = 40


def compute_item_cosine_similarity(X: np.ndarray) -> np.ndarray:
    """Compute item-item cosine similarity matrix S (float64) from binary training matrix X."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D interaction matrix X, got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Interaction matrix X contains NaN or infinite values.")

    n_items = X_arr.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    cooccurrence = X_arr.T @ X_arr
    diag = np.diag(cooccurrence)
    if np.any(diag < 0.0):
        raise ValueError("Negative diagonal entry encountered in co-occurrence matrix C.")

    norms = np.sqrt(diag)
    denom = np.outer(norms, norms)

    similarity = np.zeros((n_items, n_items), dtype=np.float64)
    np.divide(cooccurrence, denom, out=similarity, where=denom > 0.0)
    np.fill_diagonal(similarity, 0.0)

    if not np.all(np.isfinite(similarity)):
        raise ValueError("Computed item cosine similarity contains NaN or infinite values.")
    return similarity


def fit_item_knn(
    X: np.ndarray,
    item_ids: np.ndarray,
    neighbor_count: int = ITEM_KNN_DEFAULT_NEIGHBORS,
) -> np.ndarray:
    """Fit column-oriented Item-KNN weight matrix W (n_items, n_items) with top-N positive neighbors.

    Column j (W[:, j]) stores the retained positive similarities of the top `neighbor_count`
    neighbors for target item j, with deterministic tie-breaking by ascending canonical item_ids.
    """
    if neighbor_count <= 0:
        raise ValueError(f"neighbor_count must be > 0, got {neighbor_count}.")

    X_arr = np.asarray(X, dtype=np.float64)
    ids_arr = np.asarray(item_ids, dtype=np.int64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D interaction matrix X, got shape {X_arr.shape}.")
    if ids_arr.ndim != 1 or ids_arr.shape[0] != X_arr.shape[1]:
        raise ValueError(
            f"item_ids shape {ids_arr.shape} does not match X item dimension ({X_arr.shape[1]},)."
        )

    n_items = X_arr.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    similarity = compute_item_cosine_similarity(X_arr)
    weights = np.zeros((n_items, n_items), dtype=np.float64)

    for target_idx in range(n_items):
        col = similarity[:, target_idx]
        pos_indices = np.flatnonzero(col > 0.0)
        if pos_indices.size == 0:
            continue
        if pos_indices.size > neighbor_count:
            pos_sims = col[pos_indices]
            pos_ids = ids_arr[pos_indices]
            # Primary key: -similarity (descending), tie-break: +canonical item_id (ascending)
            order = np.lexsort((pos_ids, -pos_sims))
            selected = pos_indices[order[:neighbor_count]]
        else:
            selected = pos_indices
        weights[selected, target_idx] = col[selected]

    np.fill_diagonal(weights, 0.0)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Item-KNN weight matrix W contains NaN or infinite values.")
    return weights


def score_item_knn_user(X_user: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Compute raw float64 Item-KNN scores for a single user row without rounding."""
    row = np.asarray(X_user, dtype=np.float64)
    weights = np.asarray(W, dtype=np.float64)
    if row.ndim != 1 or weights.ndim != 2 or row.shape[0] != weights.shape[0]:
        raise ValueError(
            f"Incompatible shapes for Item-KNN scoring: X_user={row.shape}, W={weights.shape}."
        )
    scores = row @ weights
    if not np.all(np.isfinite(scores)):
        raise ValueError("Item-KNN user scores contain NaN or infinite values.")
    return scores
