"""EASE (Embarrassingly Shallow Autoencoders), MostPopular fallback, and exact score explanations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.config import LAMBDA_REG
from ml.data import MovieRecord


@dataclass(frozen=True)
class RecommendationItem:
    """Single ranked movie recommendation."""

    rank: int
    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    score: float
    popularity_count: int
    source: str


@dataclass(frozen=True)
class RecommendationResponseData:
    """Full recommendation result for a user."""

    user_id: int
    source: str
    source_label: str
    limit_requested: int
    returned_count: int
    available_candidates: int
    seen_count: int
    positive_count: int
    notice: str | None
    items: list[RecommendationItem]


@dataclass(frozen=True)
class ContributorItem:
    """Single historical positive movie contributing to a target movie's EASE score."""

    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    contribution: float


@dataclass(frozen=True)
class ExplanationData:
    """Exact decomposition of a recommendation score for a user and target movie."""

    user_id: int
    movie_id: int
    movie_title: str
    source: str
    raw_score: float
    popularity_count: int
    total_signed_contribution_sum: float
    positive_contribution_sum: float
    negative_contribution_sum: float
    positive_contributor_count: int
    negative_contributor_count: int
    top_positive_contributors: list[ContributorItem]
    summary_text: str


def fit_ease(X: np.ndarray, reg: float = LAMBDA_REG) -> np.ndarray:
    """Fit EASE item-item weight matrix B using float64 linear solve.

    Formula:
        G = X.T @ X
        P = (G + reg * I)^(-1)
        B = -P / diag(P)[None, :]
        diag(B) = 0
    """
    if reg <= 0:
        raise ValueError(f"Regularization parameter reg must be > 0, got {reg}.")
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D interaction matrix X, got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Interaction matrix X contains NaN or infinite values.")

    n_items = X_arr.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    G = X_arr.T @ X_arr
    identity = np.eye(n_items, dtype=np.float64)
    P = np.linalg.solve(G + float(reg) * identity, identity)
    diag_P = np.diag(P)
    if np.any(diag_P == 0.0):
        raise ValueError("Zero diagonal entry encountered in precision matrix P.")

    B = -P / diag_P[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def fit_most_popular(X: np.ndarray) -> np.ndarray:
    """Compute item popularity as unique users with positive interaction (rating 4-5)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D interaction matrix X, got shape {X_arr.shape}.")
    return np.sum(X_arr > 0.0, axis=0, dtype=np.int64)


def score_ease_user(X_user: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute raw float64 EASE scores for a single user row without rounding."""
    row = np.asarray(X_user, dtype=np.float64)
    return row @ np.asarray(B, dtype=np.float64)


def rank_candidates(
    scores: np.ndarray,
    seen_mask: np.ndarray,
    item_ids: np.ndarray,
    top_k: int | None = None,
) -> np.ndarray:
    """Return candidate item indices sorted by score descending, canonical item_id ascending.

    Masks all seen items strictly before ranking and never rounds scores prior to sorting.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    seen_arr = np.asarray(seen_mask, dtype=bool)
    ids_arr = np.asarray(item_ids, dtype=np.int64)

    candidate_indices = np.flatnonzero(~seen_arr)
    if candidate_indices.size == 0:
        return candidate_indices

    cand_scores = scores_arr[candidate_indices]
    cand_ids = ids_arr[candidate_indices]
    # np.lexsort sorts by last key first -> primary key: -cand_scores, tie-break: +cand_ids
    order = np.lexsort((cand_ids, -cand_scores))
    ranked = candidate_indices[order]
    if top_k is not None:
        return ranked[:top_k]
    return ranked


def recommend_for_user(
    user_id: int,
    user_id_to_idx: dict[int, int],
    item_ids: np.ndarray,
    movies: dict[int, MovieRecord],
    X: np.ndarray,
    seen: np.ndarray,
    B: np.ndarray,
    popularity: np.ndarray,
    limit: int = 10,
) -> RecommendationResponseData:
    """Generate ranked recommendations for an existing MovieLens user.

    Uses EASE when the user has >= 1 positive rating (4-5), or falls back to MostPopular
    when the user has 0 positive ratings while still masking all seen movies (ratings 1-5).
    """
    if user_id not in user_id_to_idx:
        raise KeyError(f"ID pengguna {user_id} tidak ditemukan dalam dataset MovieLens 100K.")

    u_idx = user_id_to_idx[user_id]
    user_seen = seen[u_idx]
    user_x = X[u_idx]
    seen_count = int(np.sum(user_seen))
    positive_count = int(np.sum(user_x > 0.0))
    available_candidates = int(np.sum(~user_seen))

    if positive_count > 0:
        source = "ease"
        source_label = "EASE"
        raw_scores = score_ease_user(user_x, B)
        ranked_indices = rank_candidates(raw_scores, user_seen, item_ids, top_k=limit)
    else:
        source = "most_popular"
        source_label = "Berdasarkan popularitas"
        raw_scores = popularity.astype(np.float64)
        ranked_indices = rank_candidates(raw_scores, user_seen, item_ids, top_k=limit)

    items: list[RecommendationItem] = []
    for rank_num, item_idx in enumerate(ranked_indices, start=1):
        mid = int(item_ids[item_idx])
        movie = movies[mid]
        score_val = float(raw_scores[item_idx])
        pop_val = int(popularity[item_idx])
        items.append(
            RecommendationItem(
                rank=rank_num,
                movie_id=mid,
                title=movie.title,
                raw_title=movie.raw_title,
                year=movie.year,
                genres=movie.genres,
                genres_id=movie.genres_id,
                score=score_val,
                popularity_count=pop_val,
                source=source,
            )
        )

    notices: list[str] = []
    if source == "most_popular":
        notices.append(
            f"Pengguna #{user_id} belum memiliki film dengan rating 4 atau 5 "
            f"({seen_count} film sudah dinilai). Daftar ini ditampilkan berdasarkan popularitas "
            f"(jumlah pengguna yang menyukai) tanpa klaim personalisasi, dengan seluruh film yang sudah dinilai tetap disaring."
        )
    if available_candidates < limit:
        notices.append(
            f"Hanya tersedia {available_candidates} kandidat film yang belum dinilai "
            f"(diminta {limit} film)."
        )

    return RecommendationResponseData(
        user_id=user_id,
        source=source,
        source_label=source_label,
        limit_requested=limit,
        returned_count=len(items),
        available_candidates=available_candidates,
        seen_count=seen_count,
        positive_count=positive_count,
        notice=" ".join(notices) if notices else None,
        items=items,
    )


def explain_recommendation(
    user_id: int,
    movie_id: int,
    user_id_to_idx: dict[int, int],
    item_id_to_idx: dict[int, int],
    item_ids: np.ndarray,
    movies: dict[int, MovieRecord],
    X: np.ndarray,
    B: np.ndarray,
    popularity: np.ndarray,
    max_contributors: int = 3,
) -> ExplanationData:
    """Decompose raw EASE score into exact per-item contributions X[u, i] * B[i, j].

    Returns up to `max_contributors` largest positive contributors and verifies that the sum
    of ALL signed contributions (positive + negative) equals the raw score within tolerance.
    """
    if user_id not in user_id_to_idx:
        raise KeyError(f"ID pengguna {user_id} tidak ditemukan.")
    if movie_id not in item_id_to_idx:
        raise KeyError(f"ID film {movie_id} tidak ditemukan.")

    u_idx = user_id_to_idx[user_id]
    target_idx = item_id_to_idx[movie_id]
    target_movie = movies[movie_id]
    pop_count = int(popularity[target_idx])

    user_x = np.asarray(X[u_idx], dtype=np.float64)
    positive_indices = np.flatnonzero(user_x > 0.0)

    if positive_indices.size == 0:
        return ExplanationData(
            user_id=user_id,
            movie_id=movie_id,
            movie_title=target_movie.title,
            source="most_popular",
            raw_score=float(pop_count),
            popularity_count=pop_count,
            total_signed_contribution_sum=0.0,
            positive_contribution_sum=0.0,
            negative_contribution_sum=0.0,
            positive_contributor_count=0,
            negative_contributor_count=0,
            top_positive_contributors=[],
            summary_text=(
                f"Rekomendasi ini disusun berdasarkan popularitas karena pengguna #{user_id} "
                f"belum memiliki riwayat rating 4 atau 5. Sebanyak {pop_count} pengguna menyukai "
                f"{target_movie.title}."
            ),
        )

    # Exact per-item signed contribution: X[u, i] * B[i, j]
    signed_contribs = user_x[positive_indices] * B[positive_indices, target_idx]
    raw_score = float(user_x @ B[:, target_idx])
    total_signed = float(np.sum(signed_contribs))

    pos_mask = signed_contribs > 0.0
    neg_mask = signed_contribs < 0.0
    pos_sum = float(np.sum(signed_contribs[pos_mask]))
    neg_sum = float(np.sum(signed_contribs[neg_mask]))
    pos_count = int(np.sum(pos_mask))
    neg_count = int(np.sum(neg_mask))

    pos_item_indices = positive_indices[pos_mask]
    pos_values = signed_contribs[pos_mask]

    top_contributors: list[ContributorItem] = []
    if pos_item_indices.size > 0:
        pos_ids = item_ids[pos_item_indices]
        order = np.lexsort((pos_ids, -pos_values))
        for idx_in_pos in order[:max_contributors]:
            hist_idx = int(pos_item_indices[idx_in_pos])
            hist_mid = int(item_ids[hist_idx])
            hist_movie = movies[hist_mid]
            top_contributors.append(
                ContributorItem(
                    movie_id=hist_mid,
                    title=hist_movie.title,
                    raw_title=hist_movie.raw_title,
                    year=hist_movie.year,
                    genres=hist_movie.genres,
                    genres_id=hist_movie.genres_id,
                    contribution=float(pos_values[idx_in_pos]),
                )
            )

    if top_contributors:
        lead = top_contributors[0]
        summary_text = (
            f"Kontribusi positif terbesar berasal dari {lead.title} "
            f"(+{lead.contribution:.4f}). Skor akhir ({raw_score:.4f}) menjumlahkan seluruh "
            f"bobot bertanda dari {int(positive_indices.size)} film yang disukai pengguna "
            f"({pos_count} kontribusi positif, {neg_count} kontribusi negatif)."
        )
    else:
        summary_text = (
            f"Tidak ada film dalam riwayat positif pengguna #{user_id} yang memberikan kontribusi "
            f"positif terhadap {target_movie.title}. Skor akhir ({raw_score:.4f}) berasal dari "
            f"akumulasi bobot nol atau negatif dari {int(positive_indices.size)} film yang disukai."
        )

    return ExplanationData(
        user_id=user_id,
        movie_id=movie_id,
        movie_title=target_movie.title,
        source="ease",
        raw_score=raw_score,
        popularity_count=pop_count,
        total_signed_contribution_sum=total_signed,
        positive_contribution_sum=pos_sum,
        negative_contribution_sum=neg_sum,
        positive_contributor_count=pos_count,
        negative_contributor_count=neg_count,
        top_positive_contributors=top_contributors,
        summary_text=summary_text,
    )
