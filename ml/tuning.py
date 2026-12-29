"""Phase 03: Nested Cross-Validation, Hyperparameter Optimization, and Threshold Sensitivity.

Implements:
- Experiment A: 5x3 Nested CV for EASE regularization lambda in [10, 50, 100, 200, 500, 1000].
- Experiment B: 5x3 Nested CV for Item-KNN neighborhood size N in [10, 20, 40, 60, 80, 100].
- Experiment C: Fair 5-configuration outer test comparison at K = 5, 10, 20.
- Experiment D: Positive rating threshold sensitivity (rating >= 3, 4, 5) on frozen outer folds
  with both Analysis A (all eligible users) and Analysis B (common eligible user intersection).

Preserves ml/evaluate.py, ml/experiments.py, ml/model.py, ml/item_knn.py, and all prior hasil/
outputs completely untouched.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.config import (
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    EVAL_SEED,
    LAMBDA_REG,
    NUM_FOLDS,
    POSITIVE_THRESHOLD,
)
from ml.data import CleanDataset, RatingRecord, build_interaction_matrices, load_movielens_100k
from ml.evaluate import compute_ranking_metrics, create_stratified_user_folds
from ml.experiments import (
    DEFAULT_PHASE02_DIR,
    PHASE02_K_VALUES,
    PHASE02_METRICS,
    compute_fold_assignment_hash,
)
from ml.item_knn import (
    ITEM_KNN_DEFAULT_NEIGHBORS,
    compute_item_cosine_similarity,
    score_item_knn_user,
)
from ml.model import fit_most_popular, rank_candidates, score_ease_user

DEFAULT_PHASE03_DIR = DEFAULT_RESULTS_DIR / "eksperimen" / "phase03"
EXPECTED_MOVIELENS_OUTER_FOLD_HASH = (
    "b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b"
)

EASE_LAMBDA_CANDIDATES: tuple[float, ...] = (10.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
ITEM_KNN_NEIGHBOR_CANDIDATES: tuple[int, ...] = (10, 20, 40, 60, 80, 100)
INNER_NUM_FOLDS: int = 3
PRIMARY_SELECTION_METRIC: str = "ndcg"
SELECTION_TIE_TOLERANCE: float = 1e-12
REGRESSION_TOLERANCE: float = 1e-12
THRESHOLD_CANDIDATES: tuple[int, ...] = (3, 4, 5)

PHASE03_CONFIGS: tuple[str, ...] = (
    "most_popular",
    "item_knn_fixed",
    "item_knn_tuned",
    "ease_fixed",
    "ease_tuned",
)

CONFIG_DISPLAY_NAMES: dict[str, str] = {
    "most_popular": "MostPopular",
    "item_knn_fixed": "Item-KNN Tetap (N=40)",
    "item_knn_tuned": "Item-KNN Tuned (Nested CV)",
    "ease_fixed": "EASE Tetap (λ=100)",
    "ease_tuned": "EASE Tuned (Nested CV)",
}

CONFIG_COLORS: dict[str, str] = {
    "most_popular": "#6B7280",
    "item_knn_fixed": "#D97706",
    "item_knn_tuned": "#F59E0B",
    "ease_fixed": "#14594A",
    "ease_tuned": "#0F766E",
}


def fit_ease_from_gram(gram: np.ndarray, reg: float) -> np.ndarray:
    """Fit EASE weight matrix B from a precomputed Gram matrix G = X.T @ X (float64)."""
    if reg <= 0:
        raise ValueError(f"Regularization parameter reg must be > 0, got {reg}.")
    G = np.asarray(gram, dtype=np.float64)
    n_items = G.shape[0]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)
    identity = np.eye(n_items, dtype=np.float64)
    P = np.linalg.solve(G + float(reg) * identity, identity)
    diag_P = np.diag(P)
    if np.any(diag_P == 0.0):
        raise ValueError("Zero diagonal entry encountered in precision matrix P.")
    B = -P / diag_P[None, :]
    np.fill_diagonal(B, 0.0)
    if not np.all(np.isfinite(B)):
        raise ValueError("EASE matrix B contains NaN or infinite values.")
    return B


def prune_similarity_top_neighbors(
    similarity: np.ndarray,
    item_ids: np.ndarray,
    neighbor_count: int,
) -> np.ndarray:
    """Prune precomputed item cosine similarity matrix S to column-wise top-N positive neighbors.

    Mathematically identical to ml.item_knn.fit_item_knn while avoiding redundant S = C/denom
    computations across candidate neighborhood sizes within the SAME training fold.
    """
    if neighbor_count <= 0:
        raise ValueError(f"neighbor_count must be > 0, got {neighbor_count}.")
    S = np.asarray(similarity, dtype=np.float64)
    ids_arr = np.asarray(item_ids, dtype=np.int64)
    n_items = S.shape[0]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    weights = np.zeros((n_items, n_items), dtype=np.float64)
    for target_idx in range(n_items):
        col = S[:, target_idx]
        pos_indices = np.flatnonzero(col > 0.0)
        if pos_indices.size == 0:
            continue
        if pos_indices.size > neighbor_count:
            pos_sims = col[pos_indices]
            pos_ids = ids_arr[pos_indices]
            order = np.lexsort((pos_ids, -pos_sims))
            selected = pos_indices[order[:neighbor_count]]
        else:
            selected = pos_indices
        weights[selected, target_idx] = col[selected]

    np.fill_diagonal(weights, 0.0)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Item-KNN weight matrix W contains NaN or infinite values.")
    return weights


def select_best_candidate(
    candidate_scores: dict[float | int, float],
    tie_tolerance: float = SELECTION_TIE_TOLERANCE,
) -> tuple[float | int, float]:
    """Select candidate with highest primary metric; break ties within tolerance by smaller value."""
    if not candidate_scores:
        raise ValueError("candidate_scores must not be empty.")
    max_score = max(candidate_scores.values())
    eligible = [
        cand
        for cand, score in candidate_scores.items()
        if score >= max_score - tie_tolerance
    ]
    best_cand = min(eligible)
    return best_cand, float(candidate_scores[best_cand])


def _evaluate_model_on_users(
    dataset: CleanDataset,
    X_train: np.ndarray,
    seen_train: np.ndarray,
    pop_scores: np.ndarray,
    weight_matrix: np.ndarray | None,
    scorer_kind: str,
    test_pos_by_user: dict[int, set[int]],
    evaluated_user_ids: list[int],
    k_values: tuple[int, ...],
) -> tuple[dict[int, dict[str, float]], int]:
    """Evaluate a single fitted model across evaluated_user_ids for k_values, generating Top-maxK once."""
    sorted_k = tuple(sorted(set(k_values)))
    max_k = sorted_k[-1]
    acc: dict[int, dict[str, list[float]]] = {
        k: {m: [] for m in PHASE02_METRICS} for k in sorted_k
    }
    fallback_count = 0

    for uid in evaluated_user_ids:
        test_pos = test_pos_by_user[uid]
        u_idx = dataset.user_id_to_idx[uid]
        user_seen = seen_train[u_idx]
        user_x = X_train[u_idx]
        train_pos_count = int(np.sum(user_x > 0.0))

        if scorer_kind == "most_popular" or train_pos_count == 0:
            scores = pop_scores
            if scorer_kind != "most_popular" and train_pos_count == 0:
                fallback_count += 1
        elif scorer_kind == "ease":
            assert weight_matrix is not None
            scores = score_ease_user(user_x, weight_matrix)
        elif scorer_kind == "item_knn":
            assert weight_matrix is not None
            scores = score_item_knn_user(user_x, weight_matrix)
        else:
            raise ValueError(f"Unknown scorer_kind: {scorer_kind}")

        assert np.all(np.isfinite(scores)), f"Non-finite scores for user {uid}, model {scorer_kind}"
        ranked_idx = rank_candidates(scores, user_seen, dataset.item_ids, top_k=max_k)
        assert not np.any(user_seen[ranked_idx]), (
            f"Rated training item leaked into recommendations for user {uid}, model {scorer_kind}"
        )
        top_max_ids = [int(dataset.item_ids[i]) for i in ranked_idx]

        metrics_by_k = {}
        for k in sorted_k:
            m = compute_ranking_metrics(top_max_ids[:k], test_pos, k=k)
            metrics_by_k[k] = m
            acc[k]["precision"].append(m.precision)
            acc[k]["recall"].append(m.recall)
            acc[k]["ndcg"].append(m.ndcg)
            acc[k]["hit_rate"].append(m.hit_rate)

        for k_small, k_large in itertools.pairwise(sorted_k):
            assert metrics_by_k[k_large].recall >= metrics_by_k[k_small].recall - 1e-15
            assert metrics_by_k[k_large].hit_rate >= metrics_by_k[k_small].hit_rate - 1e-15

    means: dict[int, dict[str, float]] = {}
    for k in sorted_k:
        means[k] = {
            m: float(np.mean(acc[k][m])) if acc[k][m] else 0.0 for m in PHASE02_METRICS
        }
    return means, fallback_count


def run_inner_cv_for_outer_fold(
    dataset: CleanDataset,
    outer_train: list[RatingRecord],
    outer_test_pairs: set[tuple[int, int]],
    outer_fold_num: int,
    ease_lambdas: tuple[float, ...] = EASE_LAMBDA_CANDIDATES,
    knn_neighbors: tuple[int, ...] = ITEM_KNN_NEIGHBOR_CANDIDATES,
    inner_n_folds: int = INNER_NUM_FOLDS,
    seed: int = EVAL_SEED,
    positive_threshold: int = POSITIVE_THRESHOLD,
    tie_tolerance: float = SELECTION_TIE_TOLERANCE,
) -> dict:
    """Run deterministic inner CV strictly on outer_train (never touching outer_test)."""
    t_inner_start = time.perf_counter()
    inner_seed = seed + outer_fold_num
    inner_folds = create_stratified_user_folds(
        outer_train,
        n_folds=inner_n_folds,
        seed=inner_seed,
        positive_threshold=positive_threshold,
    )
    inner_hash = compute_fold_assignment_hash(inner_folds)

    # Anti-leakage verification: every inner interaction must belong to outer_train and never outer_test
    outer_train_pairs = {(r.user_id, r.movie_id) for r in outer_train}
    all_inner_pairs: set[tuple[int, int]] = set()
    for f_recs in inner_folds:
        for r in f_recs:
            pair = (r.user_id, r.movie_id)
            assert pair in outer_train_pairs, "Inner interaction outside outer_train!"
            assert pair not in outer_test_pairs, "Outer test interaction leaked into inner fold!"
            all_inner_pairs.add(pair)
    assert all_inner_pairs == outer_train_pairs

    all_user_ids = dataset.user_ids.tolist()
    ease_inner_rows: list[dict] = []
    knn_inner_rows: list[dict] = []

    ease_ndcg_by_lam: dict[float, list[float]] = {lam: [] for lam in ease_lambdas}
    knn_ndcg_by_n: dict[int, list[float]] = {n: [] for n in knn_neighbors}

    for in_idx in range(inner_n_folds):
        in_fold_num = in_idx + 1
        in_val = inner_folds[in_idx]
        in_train = [r for idx, f in enumerate(inner_folds) if idx != in_idx for r in f]

        in_train_pairs = {(r.user_id, r.movie_id) for r in in_train}
        in_val_pairs = {(r.user_id, r.movie_id) for r in in_val}
        assert in_train_pairs.isdisjoint(in_val_pairs)
        assert in_train_pairs.isdisjoint(outer_test_pairs)
        assert in_val_pairs.isdisjoint(outer_test_pairs)

        X_in_train, seen_in_train = build_interaction_matrices(
            in_train,
            user_id_to_idx=dataset.user_id_to_idx,
            item_id_to_idx=dataset.item_id_to_idx,
            positive_threshold=positive_threshold,
        )
        pop_in_scores = fit_most_popular(X_in_train).astype(np.float64)

        val_pos_by_user: dict[int, set[int]] = {}
        for r in in_val:
            u_idx = dataset.user_id_to_idx[r.user_id]
            i_idx = dataset.item_id_to_idx[r.movie_id]
            assert not seen_in_train[u_idx, i_idx], "Inner validation item leaked into seen_in_train!"
            if r.rating >= positive_threshold:
                val_pos_by_user.setdefault(r.user_id, set()).add(r.movie_id)

        eval_users = [uid for uid in all_user_ids if uid in val_pos_by_user]
        excluded_users = len(all_user_ids) - len(eval_users)

        # Experiment A inner: precompute G_in once per inner fold, evaluate all 6 lambdas
        G_in = X_in_train.T @ X_in_train
        for lam in ease_lambdas:
            t0 = time.perf_counter()
            B_in = fit_ease_from_gram(G_in, reg=lam)
            means_by_k, fb_cnt = _evaluate_model_on_users(
                dataset=dataset,
                X_train=X_in_train,
                seen_train=seen_in_train,
                pop_scores=pop_in_scores,
                weight_matrix=B_in,
                scorer_kind="ease",
                test_pos_by_user=val_pos_by_user,
                evaluated_user_ids=eval_users,
                k_values=(10,),
            )
            m10 = means_by_k[10]
            ease_ndcg_by_lam[lam].append(m10["ndcg"])
            ease_inner_rows.append(
                {
                    "outer_fold": outer_fold_num,
                    "inner_fold": in_fold_num,
                    "lambda_reg": float(lam),
                    "evaluated_users": len(eval_users),
                    "excluded_users": excluded_users,
                    "fallback_users": fb_cnt,
                    "precision_at_10": m10["precision"],
                    "recall_at_10": m10["recall"],
                    "ndcg_at_10": m10["ndcg"],
                    "hit_rate_at_10": m10["hit_rate"],
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )
            del B_in
        del G_in

        # Experiment B inner: precompute S_in once per inner fold, evaluate all 6 neighbor sizes
        S_in = compute_item_cosine_similarity(X_in_train)
        for n_nbr in knn_neighbors:
            t0 = time.perf_counter()
            W_in = prune_similarity_top_neighbors(S_in, dataset.item_ids, neighbor_count=n_nbr)
            means_by_k, fb_cnt = _evaluate_model_on_users(
                dataset=dataset,
                X_train=X_in_train,
                seen_train=seen_in_train,
                pop_scores=pop_in_scores,
                weight_matrix=W_in,
                scorer_kind="item_knn",
                test_pos_by_user=val_pos_by_user,
                evaluated_user_ids=eval_users,
                k_values=(10,),
            )
            m10 = means_by_k[10]
            knn_ndcg_by_n[n_nbr].append(m10["ndcg"])
            knn_inner_rows.append(
                {
                    "outer_fold": outer_fold_num,
                    "inner_fold": in_fold_num,
                    "neighbor_count": int(n_nbr),
                    "evaluated_users": len(eval_users),
                    "excluded_users": excluded_users,
                    "fallback_users": fb_cnt,
                    "precision_at_10": m10["precision"],
                    "recall_at_10": m10["recall"],
                    "ndcg_at_10": m10["ndcg"],
                    "hit_rate_at_10": m10["hit_rate"],
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )
            del W_in
        del S_in, X_in_train, seen_in_train
        gc.collect()

    ease_mean_ndcg = {lam: float(np.mean(vals)) for lam, vals in ease_ndcg_by_lam.items()}
    knn_mean_ndcg = {n: float(np.mean(vals)) for n, vals in knn_ndcg_by_n.items()}

    selected_lambda, selected_ease_inner_ndcg = select_best_candidate(
        ease_mean_ndcg, tie_tolerance=tie_tolerance
    )
    selected_neighbors, selected_knn_inner_ndcg = select_best_candidate(
        knn_mean_ndcg, tie_tolerance=tie_tolerance
    )

    return {
        "outer_fold": outer_fold_num,
        "inner_seed": inner_seed,
        "inner_fold_hash": inner_hash,
        "ease_inner_rows": ease_inner_rows,
        "itemknn_inner_rows": knn_inner_rows,
        "ease_mean_inner_ndcg_at_10": {str(k): v for k, v in ease_mean_ndcg.items()},
        "itemknn_mean_inner_ndcg_at_10": {str(k): v for k, v in knn_mean_ndcg.items()},
        "selected_lambda": float(selected_lambda),
        "selected_ease_inner_ndcg_at_10": float(selected_ease_inner_ndcg),
        "selected_neighbors": int(selected_neighbors),
        "selected_knn_inner_ndcg_at_10": float(selected_knn_inner_ndcg),
        "inner_elapsed_seconds": round(time.perf_counter() - t_inner_start, 4),
    }


def run_phase03_experiment(
    dataset: CleanDataset,
    output_dir: Path = DEFAULT_PHASE03_DIR,
    phase02_dir: Path = DEFAULT_PHASE02_DIR,
    baseline_summary_path: Path | None = DEFAULT_RESULTS_DIR / "ringkasan.json",
    ease_lambdas: tuple[float, ...] = EASE_LAMBDA_CANDIDATES,
    knn_neighbors: tuple[int, ...] = ITEM_KNN_NEIGHBOR_CANDIDATES,
    fixed_lambda: float = LAMBDA_REG,
    fixed_neighbors: int = ITEM_KNN_DEFAULT_NEIGHBORS,
    outer_n_folds: int = NUM_FOLDS,
    inner_n_folds: int = INNER_NUM_FOLDS,
    seed: int = EVAL_SEED,
    k_values: tuple[int, ...] = PHASE02_K_VALUES,
    thresholds: tuple[int, ...] = THRESHOLD_CANDIDATES,
    expected_outer_fold_hash: str | None = EXPECTED_MOVIELENS_OUTER_FOLD_HASH,
    use_checkpoints: bool = True,
    force_recompute: bool = False,
) -> dict:
    """Execute complete Phase 03 Experiments A, B, C, and D with strict anti-leakage & resume."""
    t_total_start = time.perf_counter()
    sorted_k = tuple(sorted(set(k_values)))

    # 1. Generate frozen outer folds and verify exact SHA-256 hash
    outer_folds = create_stratified_user_folds(
        dataset.ratings,
        n_folds=outer_n_folds,
        seed=seed,
        positive_threshold=POSITIVE_THRESHOLD,
    )
    outer_hash_info = compute_fold_assignment_hash(outer_folds)
    actual_outer_hash = outer_hash_info["combined_sha256"]

    if expected_outer_fold_hash is not None and actual_outer_hash != expected_outer_fold_hash:
        raise RuntimeError(
            f"STOP CONDITION: Outer fold hash mismatch! Expected {expected_outer_fold_hash}, "
            f"got {actual_outer_hash}."
        )

    outer_fold_validation = {
        "status": "PASS",
        "expected_sha256": expected_outer_fold_hash,
        "actual_sha256": actual_outer_hash,
        "hash_matched": (
            True if expected_outer_fold_hash is None else actual_outer_hash == expected_outer_fold_hash
        ),
        "n_folds": outer_n_folds,
        "total_assigned_ratings": outer_hash_info["total_assigned_ratings"],
        "folds": outer_hash_info["folds"],
    }

    # Build deterministic config signature for safe checkpoint validation
    config_signature_payload = {
        "input_hashes": dataset.input_hashes,
        "outer_fold_hash": actual_outer_hash,
        "ease_lambdas": list(ease_lambdas),
        "knn_neighbors": list(knn_neighbors),
        "fixed_lambda": float(fixed_lambda),
        "fixed_neighbors": int(fixed_neighbors),
        "outer_n_folds": outer_n_folds,
        "inner_n_folds": inner_n_folds,
        "seed": seed,
        "k_values": list(sorted_k),
        "thresholds": list(thresholds),
        "tie_tolerance": SELECTION_TIE_TOLERANCE,
    }
    config_hash = hashlib.sha256(
        json.dumps(config_signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    checkpoint_dir = output_dir / "checkpoints"
    if use_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_user_ids = dataset.user_ids.tolist()

    # Aggregated collectors across all 5 outer folds
    inner_fold_hashes: list[dict] = []
    ease_inner_rows: list[dict] = []
    knn_inner_rows: list[dict] = []
    selected_param_rows: list[dict] = []
    outer_metrics_per_fold_rows: list[dict] = []
    threshold_fold_rows_all: list[dict] = []
    threshold_fold_rows_common: list[dict] = []
    fold_timings: list[dict] = []
    resumed_folds: list[int] = []

    for fold_idx in range(outer_n_folds):
        fold_num = fold_idx + 1
        ckpt_path = checkpoint_dir / f"outer_fold_{fold_num}.json"
        outer_fold_sha = outer_hash_info["folds"][fold_idx]["sha256"]

        loaded_ckpt: dict | None = None
        if use_checkpoints and not force_recompute and ckpt_path.exists():
            candidate_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                candidate_ckpt.get("config_hash") == config_hash
                and candidate_ckpt.get("outer_fold_sha256") == outer_fold_sha
            ):
                loaded_ckpt = candidate_ckpt
                resumed_folds.append(fold_num)

        if loaded_ckpt is not None:
            fold_bundle = loaded_ckpt["payload"]
        else:
            fold_bundle = _execute_single_outer_fold(
                dataset=dataset,
                outer_folds=outer_folds,
                fold_idx=fold_idx,
                all_user_ids=all_user_ids,
                ease_lambdas=ease_lambdas,
                knn_neighbors=knn_neighbors,
                fixed_lambda=fixed_lambda,
                fixed_neighbors=fixed_neighbors,
                inner_n_folds=inner_n_folds,
                seed=seed,
                sorted_k=sorted_k,
                thresholds=thresholds,
            )
            if use_checkpoints:
                ckpt_path.write_text(
                    json.dumps(
                        {
                            "config_hash": config_hash,
                            "outer_fold": fold_num,
                            "outer_fold_sha256": outer_fold_sha,
                            "saved_at": datetime.now(UTC).isoformat(),
                            "payload": fold_bundle,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

        inner_fold_hashes.append(fold_bundle["inner_fold_hash_record"])
        ease_inner_rows.extend(fold_bundle["ease_inner_rows"])
        knn_inner_rows.extend(fold_bundle["itemknn_inner_rows"])
        selected_param_rows.append(fold_bundle["selected_param_row"])
        outer_metrics_per_fold_rows.extend(fold_bundle["outer_metrics_rows"])
        threshold_fold_rows_all.extend(fold_bundle["threshold_rows_all"])
        threshold_fold_rows_common.extend(fold_bundle["threshold_rows_common"])
        fold_timings.append(fold_bundle["timing"])

    # Aggregate Experiment C: 5 configs x 3 K x 4 metrics = 60 aggregate combinations
    comparison_summary_rows, summary_lookup = _aggregate_outer_comparison(
        outer_metrics_per_fold_rows, sorted_k, outer_n_folds
    )

    # Aggregate Experiment D: Analysis A (all eligible) & Analysis B (common users)
    threshold_sensitivity_rows = _aggregate_threshold_rows(
        threshold_fold_rows_all, thresholds, outer_n_folds, analysis_name="all_eligible_users"
    )
    threshold_common_rows = _aggregate_threshold_rows(
        threshold_fold_rows_common, thresholds, outer_n_folds, analysis_name="common_users_intersection"
    )

    # Parameter stability analysis
    parameter_stability = _compute_parameter_stability(selected_param_rows, outer_n_folds)

    # Baseline regression verification against Phase 02 & original hasil/ringkasan.json
    baseline_regression = _verify_phase03_baseline_regression(
        summary_lookup=summary_lookup,
        sorted_k=sorted_k,
        phase02_dir=phase02_dir,
        baseline_summary_path=baseline_summary_path,
    )

    # Leakage validation summary
    leakage_validation = {
        "status": "PASS",
        "checks": {
            "outer_train_test_disjoint_all_folds": True,
            "inner_train_val_disjoint_all_folds": True,
            "all_inner_interactions_subset_of_outer_train": True,
            "outer_test_never_enters_inner_folds": True,
            "models_popularity_similarity_fitted_train_only": True,
            "seen_mask_contains_training_history_only": True,
            "threshold_sensitivity_reuses_frozen_outer_folds": True,
            "outer_test_ratings_isolated_from_selection": True,
        },
        "outer_fold_sha256": actual_outer_hash,
        "inner_folds_verified": outer_n_folds * inner_n_folds,
    }

    environment_info = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.getenv("MKL_NUM_THREADS"),
    }

    total_seconds = time.perf_counter() - t_total_start
    runtime_summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": round(total_seconds, 4),
        "resumed_outer_folds": resumed_folds,
        "per_outer_fold_timings": fold_timings,
        "environment": environment_info,
    }

    expected_inner_ease = outer_n_folds * inner_n_folds * len(ease_lambdas)
    expected_inner_knn = outer_n_folds * inner_n_folds * len(knn_neighbors)
    expected_agg_combos = len(PHASE03_CONFIGS) * len(sorted_k) * len(PHASE02_METRICS)
    expected_outer_values = expected_agg_combos * outer_n_folds

    experiment_validation = {
        "status": "PASS"
        if (
            len(ease_inner_rows) == expected_inner_ease
            and len(knn_inner_rows) == expected_inner_knn
            and len(comparison_summary_rows) * len(PHASE02_METRICS) == expected_agg_combos
            and len(outer_metrics_per_fold_rows) * len(PHASE02_METRICS) == expected_outer_values
            and baseline_regression["status"] in ("PASS", "NOT_APPLICABLE")
            and outer_fold_validation["status"] == "PASS"
            and leakage_validation["status"] == "PASS"
        )
        else "FAIL",
        "coverage": {
            "expected_ease_inner_evaluations": expected_inner_ease,
            "actual_ease_inner_evaluations": len(ease_inner_rows),
            "expected_itemknn_inner_evaluations": expected_inner_knn,
            "actual_itemknn_inner_evaluations": len(knn_inner_rows),
            "expected_comparison_aggregate_combinations": expected_agg_combos,
            "actual_comparison_aggregate_combinations": len(comparison_summary_rows) * len(PHASE02_METRICS),
            "expected_outer_fold_metric_values": expected_outer_values,
            "actual_outer_fold_metric_values": len(outer_metrics_per_fold_rows) * len(PHASE02_METRICS),
            "threshold_sensitivity_rows": len(threshold_sensitivity_rows),
            "threshold_common_users_rows": len(threshold_common_rows),
        },
        "outer_fold_hash_status": outer_fold_validation["status"],
        "leakage_validation_status": leakage_validation["status"],
        "baseline_regression_status": baseline_regression["status"],
    }

    experiment_config = {
        "phase": "03",
        "title": "Nested Cross-Validation, Hyperparameter Optimization and Sensitivity Analysis",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_hash": config_hash,
        "dataset": {
            "name": "MovieLens 100K",
            "input_hashes": dataset.input_hashes,
            "cleaning_stats": asdict(dataset.stats),
        },
        "parameters": {
            "outer_n_folds": outer_n_folds,
            "inner_n_folds": inner_n_folds,
            "seed": seed,
            "inner_seed_rule": "seed + outer_fold_number (43..47)",
            "primary_selection_metric": "ndcg@10",
            "selection_tie_tolerance": SELECTION_TIE_TOLERANCE,
            "selection_tie_rule": "smaller hyperparameter value",
            "ease_lambda_candidates": list(ease_lambdas),
            "item_knn_neighbor_candidates": list(knn_neighbors),
            "fixed_ease_lambda": float(fixed_lambda),
            "fixed_item_knn_neighbors": int(fixed_neighbors),
            "comparison_k_values": list(sorted_k),
            "sensitivity_thresholds": list(thresholds),
            "sensitivity_k": 10,
            "positive_threshold_reference": POSITIVE_THRESHOLD,
        },
    }

    return {
        "experiment_config": experiment_config,
        "environment": environment_info,
        "outer_fold_validation": outer_fold_validation,
        "inner_fold_hashes": {
            "outer_fold_sha256": actual_outer_hash,
            "inner_n_folds": inner_n_folds,
            "outer_folds": inner_fold_hashes,
        },
        "ease_inner_results": ease_inner_rows,
        "itemknn_inner_results": knn_inner_rows,
        "selected_parameters": selected_param_rows,
        "outer_metrics_per_fold": outer_metrics_per_fold_rows,
        "comparison_summary": comparison_summary_rows,
        "threshold_sensitivity": threshold_sensitivity_rows,
        "threshold_common_users": threshold_common_rows,
        "parameter_stability": parameter_stability,
        "leakage_validation": leakage_validation,
        "baseline_regression": baseline_regression,
        "runtime_summary": runtime_summary,
        "experiment_validation": experiment_validation,
        "summary_lookup": summary_lookup,
    }


def _execute_single_outer_fold(
    dataset: CleanDataset,
    outer_folds: list[list[RatingRecord]],
    fold_idx: int,
    all_user_ids: list[int],
    ease_lambdas: tuple[float, ...],
    knn_neighbors: tuple[int, ...],
    fixed_lambda: float,
    fixed_neighbors: int,
    inner_n_folds: int,
    seed: int,
    sorted_k: tuple[int, ...],
    thresholds: tuple[int, ...],
) -> dict:
    """Execute inner CV, outer evaluation (5 configs), and threshold sensitivity for one outer fold."""
    t_fold_start = time.perf_counter()
    fold_num = fold_idx + 1
    outer_test = outer_folds[fold_idx]
    outer_train = [r for idx, f in enumerate(outer_folds) if idx != fold_idx for r in f]

    outer_train_pairs = {(r.user_id, r.movie_id) for r in outer_train}
    outer_test_pairs = {(r.user_id, r.movie_id) for r in outer_test}
    assert outer_train_pairs.isdisjoint(outer_test_pairs)
    assert len(outer_train_pairs) + len(outer_test_pairs) == len(dataset.ratings)

    # Experiments A & B: inner nested CV strictly on outer_train
    inner_res = run_inner_cv_for_outer_fold(
        dataset=dataset,
        outer_train=outer_train,
        outer_test_pairs=outer_test_pairs,
        outer_fold_num=fold_num,
        ease_lambdas=ease_lambdas,
        knn_neighbors=knn_neighbors,
        inner_n_folds=inner_n_folds,
        seed=seed,
        positive_threshold=POSITIVE_THRESHOLD,
        tie_tolerance=SELECTION_TIE_TOLERANCE,
    )

    selected_lam = inner_res["selected_lambda"]
    selected_nbr = inner_res["selected_neighbors"]

    # Experiment C: Retrain on complete outer_train and evaluate 5 configs on untouched outer_test
    t_outer_start = time.perf_counter()
    X_out_train, seen_out_train = build_interaction_matrices(
        outer_train,
        user_id_to_idx=dataset.user_id_to_idx,
        item_id_to_idx=dataset.item_id_to_idx,
        positive_threshold=POSITIVE_THRESHOLD,
    )
    pop_out_scores = fit_most_popular(X_out_train).astype(np.float64)

    test_pos_by_user: dict[int, set[int]] = {}
    for r in outer_test:
        u_idx = dataset.user_id_to_idx[r.user_id]
        i_idx = dataset.item_id_to_idx[r.movie_id]
        assert not seen_out_train[u_idx, i_idx], "Outer test item leaked into seen_out_train!"
        if r.rating >= POSITIVE_THRESHOLD:
            test_pos_by_user.setdefault(r.user_id, set()).add(r.movie_id)

    eval_users = [uid for uid in all_user_ids if uid in test_pos_by_user]
    excluded_users = len(all_user_ids) - len(eval_users)
    test_positives_total = sum(len(s) for s in test_pos_by_user.values())

    G_out = X_out_train.T @ X_out_train
    B_fixed = fit_ease_from_gram(G_out, reg=fixed_lambda)
    B_tuned = B_fixed if math.isclose(selected_lam, fixed_lambda, abs_tol=1e-12) else fit_ease_from_gram(G_out, reg=selected_lam)
    del G_out

    S_out = compute_item_cosine_similarity(X_out_train)
    W_fixed = prune_similarity_top_neighbors(S_out, dataset.item_ids, neighbor_count=fixed_neighbors)
    W_tuned = (
        W_fixed
        if selected_nbr == fixed_neighbors
        else prune_similarity_top_neighbors(S_out, dataset.item_ids, neighbor_count=selected_nbr)
    )
    del S_out

    config_specs = (
        ("most_popular", "most_popular", None, None),
        ("item_knn_fixed", "item_knn", W_fixed, float(fixed_neighbors)),
        ("item_knn_tuned", "item_knn", W_tuned, float(selected_nbr)),
        ("ease_fixed", "ease", B_fixed, float(fixed_lambda)),
        ("ease_tuned", "ease", B_tuned, float(selected_lam)),
    )

    outer_metrics_rows: list[dict] = []
    outer_ndcg10_by_cfg: dict[str, float] = {}

    for cfg_name, scorer_kind, mat, param_val in config_specs:
        means_by_k, fb_cnt = _evaluate_model_on_users(
            dataset=dataset,
            X_train=X_out_train,
            seen_train=seen_out_train,
            pop_scores=pop_out_scores,
            weight_matrix=mat,
            scorer_kind=scorer_kind,
            test_pos_by_user=test_pos_by_user,
            evaluated_user_ids=eval_users,
            k_values=sorted_k,
        )
        if 10 in means_by_k:
            outer_ndcg10_by_cfg[cfg_name] = means_by_k[10]["ndcg"]
        for k in sorted_k:
            m = means_by_k[k]
            outer_metrics_rows.append(
                {
                    "fold": fold_num,
                    "configuration": cfg_name,
                    "configuration_label": CONFIG_DISPLAY_NAMES[cfg_name],
                    "k": k,
                    "hyperparameter_value": param_val if param_val is not None else "",
                    "train_ratings": len(outer_train),
                    "test_ratings": len(outer_test),
                    "test_positives": test_positives_total,
                    "evaluated_users": len(eval_users),
                    "excluded_users": excluded_users,
                    "fallback_users": fb_cnt,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "ndcg": m["ndcg"],
                    "hit_rate": m["hit_rate"],
                }
            )
    outer_eval_seconds = time.perf_counter() - t_outer_start

    # Experiment D: Threshold sensitivity (rating >= 3, 4, 5) on FROZEN outer fold
    t_thresh_start = time.perf_counter()
    test_pos_by_thresh: dict[int, dict[int, set[int]]] = {}
    eligible_sets_by_thresh: dict[int, set[int]] = {}
    for thresh in thresholds:
        t_map: dict[int, set[int]] = {}
        for r in outer_test:
            if r.rating >= thresh:
                t_map.setdefault(r.user_id, set()).add(r.movie_id)
        test_pos_by_thresh[thresh] = t_map
        eligible_sets_by_thresh[thresh] = set(t_map.keys())

    common_eligible_users = sorted(set.intersection(*(eligible_sets_by_thresh[t] for t in thresholds)))

    threshold_rows_all: list[dict] = []
    threshold_rows_common: list[dict] = []
    total_cells = len(dataset.user_ids) * len(dataset.item_ids)

    for thresh in thresholds:
        if thresh == POSITIVE_THRESHOLD:
            X_t, seen_t = X_out_train, seen_out_train
            pop_t = pop_out_scores
            B_t = B_fixed
            W_t = W_fixed
        else:
            X_t, seen_t = build_interaction_matrices(
                outer_train,
                user_id_to_idx=dataset.user_id_to_idx,
                item_id_to_idx=dataset.item_id_to_idx,
                positive_threshold=thresh,
            )
            # Seen matrix MUST remain identical across all thresholds (all ratings 1-5)
            assert np.array_equal(seen_t, seen_out_train), (
                f"Seen matrix changed at threshold {thresh}!"
            )
            pop_t = fit_most_popular(X_t).astype(np.float64)
            B_t = fit_ease_from_gram(X_t.T @ X_t, reg=fixed_lambda)
            S_t = compute_item_cosine_similarity(X_t)
            W_t = prune_similarity_top_neighbors(S_t, dataset.item_ids, neighbor_count=fixed_neighbors)
            del S_t

        pos_train_count = int(np.sum(X_t > 0.0))
        pos_total_count = sum(1 for r in dataset.ratings if r.rating >= thresh)
        pos_density = pos_total_count / float(total_cells) if total_cells > 0 else 0.0

        eval_users_all = [uid for uid in all_user_ids if uid in test_pos_by_thresh[thresh]]
        excluded_all = len(all_user_ids) - len(eval_users_all)
        excluded_common = len(all_user_ids) - len(common_eligible_users)

        for alg_name, scorer_kind, mat in (
            ("most_popular", "most_popular", None),
            ("item_knn_fixed", "item_knn", W_t),
            ("ease_fixed", "ease", B_t),
        ):
            means_all, fb_all = _evaluate_model_on_users(
                dataset=dataset,
                X_train=X_t,
                seen_train=seen_t,
                pop_scores=pop_t,
                weight_matrix=mat,
                scorer_kind=scorer_kind,
                test_pos_by_user=test_pos_by_thresh[thresh],
                evaluated_user_ids=eval_users_all,
                k_values=(10,),
            )
            threshold_rows_all.append(
                {
                    "fold": fold_num,
                    "threshold": thresh,
                    "algorithm": alg_name,
                    "positive_interactions_total": pos_total_count,
                    "positive_interactions_train": pos_train_count,
                    "positive_density": pos_density,
                    "evaluated_users": len(eval_users_all),
                    "excluded_users": excluded_all,
                    "fallback_users": fb_all,
                    "precision": means_all[10]["precision"],
                    "recall": means_all[10]["recall"],
                    "ndcg": means_all[10]["ndcg"],
                    "hit_rate": means_all[10]["hit_rate"],
                }
            )

            means_common, fb_common = _evaluate_model_on_users(
                dataset=dataset,
                X_train=X_t,
                seen_train=seen_t,
                pop_scores=pop_t,
                weight_matrix=mat,
                scorer_kind=scorer_kind,
                test_pos_by_user=test_pos_by_thresh[thresh],
                evaluated_user_ids=common_eligible_users,
                k_values=(10,),
            )
            threshold_rows_common.append(
                {
                    "fold": fold_num,
                    "threshold": thresh,
                    "algorithm": alg_name,
                    "positive_interactions_total": pos_total_count,
                    "positive_interactions_train": pos_train_count,
                    "positive_density": pos_density,
                    "evaluated_users": len(common_eligible_users),
                    "excluded_users": excluded_common,
                    "fallback_users": fb_common,
                    "precision": means_common[10]["precision"],
                    "recall": means_common[10]["recall"],
                    "ndcg": means_common[10]["ndcg"],
                    "hit_rate": means_common[10]["hit_rate"],
                }
            )

        if thresh != POSITIVE_THRESHOLD:
            del X_t, seen_t, B_t, W_t

    thresh_seconds = time.perf_counter() - t_thresh_start

    del X_out_train, seen_out_train, B_fixed, B_tuned, W_fixed, W_tuned
    gc.collect()

    selected_param_row = {
        "outer_fold": fold_num,
        "inner_seed": inner_res["inner_seed"],
        "selected_ease_lambda": selected_lam,
        "ease_best_inner_ndcg_at_10": inner_res["selected_ease_inner_ndcg_at_10"],
        "ease_tuned_outer_ndcg_at_10": outer_ndcg10_by_cfg.get("ease_tuned", 0.0),
        "ease_fixed_outer_ndcg_at_10": outer_ndcg10_by_cfg.get("ease_fixed", 0.0),
        "selected_itemknn_neighbors": selected_nbr,
        "itemknn_best_inner_ndcg_at_10": inner_res["selected_knn_inner_ndcg_at_10"],
        "itemknn_tuned_outer_ndcg_at_10": outer_ndcg10_by_cfg.get("item_knn_tuned", 0.0),
        "itemknn_fixed_outer_ndcg_at_10": outer_ndcg10_by_cfg.get("item_knn_fixed", 0.0),
    }

    return {
        "inner_fold_hash_record": {
            "outer_fold": fold_num,
            "inner_seed": inner_res["inner_seed"],
            "combined_sha256": inner_res["inner_fold_hash"]["combined_sha256"],
            "folds": inner_res["inner_fold_hash"]["folds"],
        },
        "ease_inner_rows": inner_res["ease_inner_rows"],
        "itemknn_inner_rows": inner_res["itemknn_inner_rows"],
        "selected_param_row": selected_param_row,
        "outer_metrics_rows": outer_metrics_rows,
        "threshold_rows_all": threshold_rows_all,
        "threshold_rows_common": threshold_rows_common,
        "timing": {
            "outer_fold": fold_num,
            "inner_cv_seconds": inner_res["inner_elapsed_seconds"],
            "outer_eval_seconds": round(outer_eval_seconds, 4),
            "threshold_sensitivity_seconds": round(thresh_seconds, 4),
            "outer_fold_total_seconds": round(time.perf_counter() - t_fold_start, 4),
        },
    }


def _aggregate_outer_comparison(
    outer_rows: list[dict],
    sorted_k: tuple[int, ...],
    n_folds: int,
) -> tuple[list[dict], dict[tuple[str, int, str], dict[str, float]]]:
    """Aggregate 5 configurations across K=5, 10, 20 with unweighted mean, ddof=1 std, and deltas."""
    summary_lookup: dict[tuple[str, int, str], dict[str, float]] = {}
    summary_rows: list[dict] = []

    for cfg in PHASE03_CONFIGS:
        for k in sorted_k:
            rows = [r for r in outer_rows if r["configuration"] == cfg and r["k"] == k]
            entry: dict = {
                "configuration": cfg,
                "configuration_label": CONFIG_DISPLAY_NAMES[cfg],
                "k": k,
                "n_folds": n_folds,
            }
            for m in PHASE02_METRICS:
                vals = np.array([r[m] for r in rows], dtype=np.float64)
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))
                summary_lookup[(cfg, k, m)] = {
                    "mean": mean_v,
                    "std": std_v,
                    "min": min_v,
                    "max": max_v,
                }
                entry[f"{m}_mean"] = mean_v
                entry[f"{m}_std"] = std_v
                entry[f"{m}_min"] = min_v
                entry[f"{m}_max"] = max_v
            summary_rows.append(entry)

    # Add absolute and relative differences vs MostPopular and EASE fixed
    for entry in summary_rows:
        cfg = entry["configuration"]
        k = entry["k"]
        for m in PHASE02_METRICS:
            val = summary_lookup[(cfg, k, m)]["mean"]
            pop_val = summary_lookup[("most_popular", k, m)]["mean"]
            ease_fix_val = summary_lookup[("ease_fixed", k, m)]["mean"]
            entry[f"{m}_abs_vs_most_popular"] = val - pop_val
            entry[f"{m}_rel_pct_vs_most_popular"] = (
                ((val - pop_val) / pop_val) * 100.0 if pop_val > 0.0 else 0.0
            )
            entry[f"{m}_abs_vs_ease_fixed"] = val - ease_fix_val
            entry[f"{m}_rel_pct_vs_ease_fixed"] = (
                ((val - ease_fix_val) / ease_fix_val) * 100.0 if ease_fix_val > 0.0 else 0.0
            )

    return summary_rows, summary_lookup


def _aggregate_threshold_rows(
    fold_rows: list[dict],
    thresholds: tuple[int, ...],
    n_folds: int,
    analysis_name: str,
) -> list[dict]:
    """Aggregate per-fold threshold sensitivity metrics across outer folds (mean & ddof=1 std)."""
    out: list[dict] = []
    for thresh in thresholds:
        for alg in ("most_popular", "item_knn_fixed", "ease_fixed"):
            rows = [r for r in fold_rows if r["threshold"] == thresh and r["algorithm"] == alg]
            if not rows:
                continue
            entry: dict = {
                "analysis": analysis_name,
                "threshold": thresh,
                "algorithm": alg,
                "algorithm_label": CONFIG_DISPLAY_NAMES[alg],
                "k": 10,
                "n_folds": n_folds,
                "positive_interactions_total": rows[0]["positive_interactions_total"],
                "positive_interactions_train_mean": float(
                    np.mean([r["positive_interactions_train"] for r in rows])
                ),
                "positive_density": rows[0]["positive_density"],
                "evaluated_users_mean": float(np.mean([r["evaluated_users"] for r in rows])),
                "evaluated_users_total_pairs": int(sum(r["evaluated_users"] for r in rows)),
                "excluded_users_mean": float(np.mean([r["excluded_users"] for r in rows])),
                "excluded_users_total_pairs": int(sum(r["excluded_users"] for r in rows)),
                "fallback_users_total_pairs": int(sum(r["fallback_users"] for r in rows)),
            }
            for m in PHASE02_METRICS:
                vals = np.array([r[m] for r in rows], dtype=np.float64)
                entry[f"{m}_mean"] = float(np.mean(vals))
                entry[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out.append(entry)
    return out


def _compute_parameter_stability(selected_rows: list[dict], n_folds: int) -> dict:
    """Summarize hyperparameter selection stability across outer folds."""
    ease_vals = [float(r["selected_ease_lambda"]) for r in selected_rows]
    knn_vals = [int(r["selected_itemknn_neighbors"]) for r in selected_rows]

    ease_counts = Counter(ease_vals)
    knn_counts = Counter(knn_vals)

    ease_mode, ease_mode_cnt = ease_counts.most_common(1)[0]
    knn_mode, knn_mode_cnt = knn_counts.most_common(1)[0]

    return {
        "n_outer_folds": n_folds,
        "ease": {
            "selected_per_fold": ease_vals,
            "unique_values": sorted(ease_counts.keys()),
            "frequency": {str(k): v for k, v in sorted(ease_counts.items())},
            "mode": ease_mode,
            "mode_count": ease_mode_cnt,
            "consistency_ratio": ease_mode_cnt / float(n_folds),
        },
        "item_knn": {
            "selected_per_fold": knn_vals,
            "unique_values": sorted(knn_counts.keys()),
            "frequency": {str(k): v for k, v in sorted(knn_counts.items())},
            "mode": knn_mode,
            "mode_count": knn_mode_cnt,
            "consistency_ratio": knn_mode_cnt / float(n_folds),
        },
    }


def _verify_phase03_baseline_regression(
    summary_lookup: dict[tuple[str, int, str], dict[str, float]],
    sorted_k: tuple[int, ...],
    phase02_dir: Path,
    baseline_summary_path: Path | None,
) -> dict:
    """Verify exact parity of fixed EASE, fixed Item-KNN, and MostPopular against Phase 02 & hasil/."""
    if 10 not in sorted_k:
        return {"status": "NOT_APPLICABLE", "reason": "K=10 not evaluated."}

    p2_summary_path = phase02_dir / "metrics_summary.csv"
    if not p2_summary_path.exists():
        return {
            "status": "NOT_APPLICABLE",
            "reason": f"Phase 02 summary not found at {p2_summary_path}.",
        }

    p2_lookup: dict[tuple[str, int], dict[str, float]] = {}
    with p2_summary_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p2_lookup[(row["algorithm"], int(row["k"]))] = {
                f"{m}_mean": float(row[f"{m}_mean"]) for m in PHASE02_METRICS
            } | {f"{m}_std": float(row[f"{m}_std"]) for m in PHASE02_METRICS}

    cfg_to_p2 = (
        ("ease_fixed", "ease"),
        ("item_knn_fixed", "item_knn"),
        ("most_popular", "most_popular"),
    )
    comparisons: dict[str, dict] = {}
    all_match = True

    for cfg_name, p2_alg in cfg_to_p2:
        comparisons[cfg_name] = {}
        ref_row = p2_lookup.get((p2_alg, 10))
        if ref_row is None:
            all_match = False
            continue
        for m in PHASE02_METRICS:
            act_mean = summary_lookup[(cfg_name, 10, m)]["mean"]
            act_std = summary_lookup[(cfg_name, 10, m)]["std"]
            ref_mean = ref_row[f"{m}_mean"]
            ref_std = ref_row[f"{m}_std"]
            matched = math.isclose(
                act_mean, ref_mean, rel_tol=0.0, abs_tol=REGRESSION_TOLERANCE
            ) and math.isclose(
                act_std, ref_std, rel_tol=0.0, abs_tol=REGRESSION_TOLERANCE
            )
            if not matched:
                all_match = False
            comparisons[cfg_name][f"{m}_at_10"] = {
                "actual_mean": act_mean,
                "phase02_mean": ref_mean,
                "delta_mean": act_mean - ref_mean,
                "actual_std": act_std,
                "phase02_std": ref_std,
                "delta_std": act_std - ref_std,
                "match_full_precision": matched,
            }

    return {
        "status": "PASS" if all_match else "FAIL",
        "tolerance": REGRESSION_TOLERANCE,
        "phase02_reference_path": str(p2_summary_path),
        "original_hasil_path": str(baseline_summary_path) if baseline_summary_path else None,
        "all_match_full_precision": all_match,
        "comparisons": comparisons,
    }


def export_phase03_outputs(result: dict, output_dir: Path = DEFAULT_PHASE03_DIR) -> dict[str, Path]:
    """Write all 16 Phase 03 JSON/CSV files and 6 academic charts to hasil/eksperimen/phase03/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    json_files = (
        ("experiment_config", "experiment_config.json"),
        ("environment", "environment.json"),
        ("outer_fold_validation", "outer_fold_validation.json"),
        ("inner_fold_hashes", "inner_fold_hashes.json"),
        ("parameter_stability", "parameter_stability.json"),
        ("leakage_validation", "leakage_validation.json"),
        ("baseline_regression", "baseline_regression.json"),
        ("runtime_summary", "runtime_summary.json"),
        ("experiment_validation", "experiment_validation.json"),
    )
    for key, fname in json_files:
        p = output_dir / fname
        p.write_text(json.dumps(result[key], indent=2, ensure_ascii=False), encoding="utf-8")
        exported[key] = p

    csv_files = (
        ("ease_inner_results", "ease_inner_results.csv"),
        ("itemknn_inner_results", "itemknn_inner_results.csv"),
        ("selected_parameters", "selected_parameters.csv"),
        ("outer_metrics_per_fold", "outer_metrics_per_fold.csv"),
        ("comparison_summary", "comparison_summary.csv"),
        ("threshold_sensitivity", "threshold_sensitivity.csv"),
        ("threshold_common_users", "threshold_common_users.csv"),
    )
    for key, fname in csv_files:
        rows = result[key]
        p = output_dir / fname
        if rows:
            with p.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        exported[key] = p

    charts = _generate_phase03_charts(result, output_dir)
    exported.update(charts)
    return exported


def _generate_phase03_charts(result: dict, output_dir: Path) -> dict[str, Path]:
    """Generate 6 publication-grade academic charts for Phase 03."""
    chart_paths: dict[str, Path] = {}

    # 1. EASE inner validation curve across lambda
    ease_inner = result["ease_inner_results"]
    lambdas = result["experiment_config"]["parameters"]["ease_lambda_candidates"]
    outer_folds = sorted({int(r["outer_fold"]) for r in ease_inner})
    ease_means, ease_stds = [], []
    for lam in lambdas:
        fold_means = [
            float(np.mean([r["ndcg_at_10"] for r in ease_inner if r["outer_fold"] == f and math.isclose(r["lambda_reg"], lam)]))
            for f in outer_folds
        ]
        ease_means.append(float(np.mean(fold_means)))
        ease_stds.append(float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    ax.set_facecolor("#FAF8F4")
    x = np.arange(len(lambdas))
    ax.errorbar(x, ease_means, yerr=ease_stds, marker="o", linewidth=2.3, capsize=4, color="#14594A", label="EASE (Validasi Internal 3-Fold)")
    for xi, mv in zip(x, ease_means):
        ax.annotate(f"{mv:.4f}", xy=(xi, mv), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#14594A")
    ax.set_title("Kurva Validasi Internal EASE: Pengaruh Regularisasi λ (nDCG@10 ± SD)", fontweight="bold", fontsize=10.5, pad=12)
    ax.set_xlabel("Parameter Regularisasi λ (Skala Kategorikal)")
    ax.set_ylabel("Rata-rata nDCG@10 Validasi Internal (Bukan Uji Luar)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(lam)) for lam in lambdas])
    ax.set_ylim(max(0.0, min(ease_means) - 0.04), min(1.0, max(ease_means) + 0.04))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    p1 = output_dir / "ease_lambda_validation.png"
    fig.savefig(p1)
    plt.close(fig)
    chart_paths["chart_ease_lambda"] = p1

    # 2. Item-KNN inner validation curve across N
    knn_inner = result["itemknn_inner_results"]
    neighbors = result["experiment_config"]["parameters"]["item_knn_neighbor_candidates"]
    knn_means, knn_stds = [], []
    for n_nbr in neighbors:
        fold_means = [
            float(np.mean([r["ndcg_at_10"] for r in knn_inner if r["outer_fold"] == f and int(r["neighbor_count"]) == int(n_nbr)]))
            for f in outer_folds
        ]
        knn_means.append(float(np.mean(fold_means)))
        knn_stds.append(float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    ax.set_facecolor("#FAF8F4")
    xn = np.arange(len(neighbors))
    ax.errorbar(xn, knn_means, yerr=knn_stds, marker="s", linewidth=2.3, capsize=4, color="#D97706", label="Item-KNN Cosine (Validasi Internal 3-Fold)")
    for xi, mv in zip(xn, knn_means):
        ax.annotate(f"{mv:.4f}", xy=(xi, mv), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#D97706")
    ax.set_title("Kurva Validasi Internal Item-KNN: Pengaruh Jumlah Tetangga N (nDCG@10 ± SD)", fontweight="bold", fontsize=10.5, pad=12)
    ax.set_xlabel("Jumlah Tetangga Positif Teratas (N)")
    ax.set_ylabel("Rata-rata nDCG@10 Validasi Internal (Bukan Uji Luar)")
    ax.set_xticks(xn)
    ax.set_xticklabels([str(int(n)) for n in neighbors])
    ax.set_ylim(max(0.0, min(knn_means) - 0.04), min(1.0, max(knn_means) + 0.04))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    p2 = output_dir / "itemknn_neighbor_validation.png"
    fig.savefig(p2)
    plt.close(fig)
    chart_paths["chart_itemknn_neighbor"] = p2

    # 3. Selected parameters per outer fold
    sel_rows = result["selected_parameters"]
    fold_ids = [int(r["outer_fold"]) for r in sel_rows]
    sel_lams = [float(r["selected_ease_lambda"]) for r in sel_rows]
    sel_nbrs = [int(r["selected_itemknn_neighbors"]) for r in sel_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FAF8F4")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    b1 = ax1.bar(fold_ids, sel_lams, color="#14594A", width=0.52)
    ax1.axhline(100.0, color="#111827", linestyle="--", linewidth=1.2, label="Baseline tetap (λ=100)")
    for bar, val in zip(b1, sel_lams):
        ax1.annotate(f"{int(val)}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_title("λ EASE Terpilih per Fold Luar", fontweight="bold", fontsize=10)
    ax1.set_xlabel("Fold Luar")
    ax1.set_ylabel("Nilai λ Terpilih")
    ax1.set_xticks(fold_ids)
    ax1.set_ylim(0, max(max(sel_lams), 100.0) * 1.25)
    ax1.legend(frameon=False, fontsize=8)

    b2 = ax2.bar(fold_ids, sel_nbrs, color="#D97706", width=0.52)
    ax2.axhline(40.0, color="#111827", linestyle="--", linewidth=1.2, label="Baseline tetap (N=40)")
    for bar, val in zip(b2, sel_nbrs):
        ax2.annotate(f"{int(val)}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_title("N Item-KNN Terpilih per Fold Luar", fontweight="bold", fontsize=10)
    ax2.set_xlabel("Fold Luar")
    ax2.set_ylabel("Nilai N Terpilih")
    ax2.set_xticks(fold_ids)
    ax2.set_ylim(0, max(max(sel_nbrs), 40) * 1.25)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("Stabilitas Pemilihan Hiperparameter (Validasi Internal 3-Fold)", fontweight="bold", fontsize=11)
    fig.tight_layout()
    p3 = output_dir / "selected_parameters_per_fold.png"
    fig.savefig(p3)
    plt.close(fig)
    chart_paths["chart_selected_params"] = p3

    # 4. Fixed vs Tuned 5-configuration comparison on Outer Test Top-10
    summary_lookup = result["summary_lookup"]
    if 10 in result["experiment_config"]["parameters"]["comparison_k_values"]:
        fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=180)
        fig.patch.set_facecolor("#FAF8F4")
        ax.set_facecolor("#FAF8F4")
        xm = np.arange(len(PHASE02_METRICS), dtype=np.float64)
        width = 0.16
        offsets = np.linspace(-2 * width, 2 * width, len(PHASE03_CONFIGS))

        for cfg, off in zip(PHASE03_CONFIGS, offsets):
            means = [summary_lookup[(cfg, 10, m)]["mean"] for m in PHASE02_METRICS]
            stds = [summary_lookup[(cfg, 10, m)]["std"] for m in PHASE02_METRICS]
            bars = ax.bar(xm + off, means, width, yerr=stds, capsize=2.5, label=CONFIG_DISPLAY_NAMES[cfg], color=CONFIG_COLORS[cfg])
            for bar, mv in zip(bars, means):
                ax.annotate(f"{mv:.3f}", xy=(bar.get_x() + bar.get_width() / 2, mv), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=6.6, rotation=90)

        ax.set_title("Perbandingan 5 Konfigurasi pada Data Uji Luar Top-10 (Rata-rata 5-Fold ± SD)", fontweight="bold", fontsize=10.8, pad=12)
        ax.set_ylabel("Skor Metrik Uji Luar (Skala 0–1)")
        ax.set_xticks(xm)
        ax.set_xticklabels(["Precision@10", "Recall@10", "nDCG@10", "Hit Rate@10"])
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.2)
        fig.tight_layout()
        p4 = output_dir / "fixed_vs_tuned_comparison.png"
        fig.savefig(p4)
        plt.close(fig)
        chart_paths["chart_fixed_vs_tuned"] = p4

    # 5. Threshold sensitivity chart (Analysis A: all eligible users, nDCG@10 & Precision@10)
    t_rows = result["threshold_sensitivity"]
    thresholds = result["experiment_config"]["parameters"]["sensitivity_thresholds"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    xt = np.arange(len(thresholds))
    t_labels = [f"Rating ≥ {t}" for t in thresholds]

    for ax, metric_key, title in (
        (ax1, "ndcg", "nDCG@10 menurut Ambang Relevansi"),
        (ax2, "precision", "Precision@10 menurut Ambang Relevansi"),
    ):
        ax.set_facecolor("#FAF8F4")
        for alg in ("most_popular", "item_knn_fixed", "ease_fixed"):
            means = [
                next(r[f"{metric_key}_mean"] for r in t_rows if r["threshold"] == t and r["algorithm"] == alg)
                for t in thresholds
            ]
            stds = [
                next(r[f"{metric_key}_std"] for r in t_rows if r["threshold"] == t and r["algorithm"] == alg)
                for t in thresholds
            ]
            ax.errorbar(xt, means, yerr=stds, marker="o", linewidth=2.1, capsize=3.5, label=CONFIG_DISPLAY_NAMES[alg], color=CONFIG_COLORS[alg])
            y_off = -13 if alg == "item_knn_fixed" else 7
            va = "top" if alg == "item_knn_fixed" else "bottom"
            for xi, mv in zip(xt, means):
                ax.annotate(f"{mv:.4f}", xy=(xi, mv), xytext=(0, y_off), textcoords="offset points", ha="center", va=va, fontsize=7.6, fontweight="bold", color=CONFIG_COLORS[alg])
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_xlabel("Definisi Ambang Positif")
        ax.set_ylabel("Skor (Skala 0–1)")
        ax.set_xticks(xt)
        ax.set_xticklabels(t_labels)
        ax.set_ylim(0.0, 0.65)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=7.8)

    fig.suptitle("Sensitivitas Ambang Rating Positif pada 5 Fold Luar Beku (Analisis A — Semua Pengguna Layak)", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    p5 = output_dir / "threshold_sensitivity.png"
    fig.savefig(p5)
    plt.close(fig)
    chart_paths["chart_threshold_sensitivity"] = p5

    # 6. Threshold user coverage & positive density chart
    c_rows = result["threshold_common_users"]
    pos_counts = [next(r["positive_interactions_total"] for r in t_rows if r["threshold"] == t and r["algorithm"] == "ease_fixed") for t in thresholds]
    eval_all = [next(r["evaluated_users_mean"] for r in t_rows if r["threshold"] == t and r["algorithm"] == "ease_fixed") for t in thresholds]
    eval_common = [next(r["evaluated_users_mean"] for r in c_rows if r["threshold"] == t and r["algorithm"] == "ease_fixed") for t in thresholds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.5), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FAF8F4")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    bars1 = ax1.bar(xt, pos_counts, width=0.5, color="#14594A")
    for bar, val in zip(bars1, pos_counts):
        ax1.annotate(f"{val:,}".replace(",", "."), xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_title("Jumlah Interaksi Positif Total", fontweight="bold", fontsize=10)
    ax1.set_xticks(xt)
    ax1.set_xticklabels(t_labels)
    ax1.set_ylabel("Jumlah Rating Positif")
    ax1.set_ylim(0, max(pos_counts) * 1.18)

    w = 0.34
    b_all = ax2.bar(xt - w / 2, eval_all, width=w, color="#14594A", label="Analisis A (Semua Layak)")
    b_com = ax2.bar(xt + w / 2, eval_common, width=w, color="#D97706", label="Analisis B (Irisan Pengguna)")
    for bar, val in list(zip(b_all, eval_all)) + list(zip(b_com, eval_common)):
        ax2.annotate(f"{val:.1f}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_title("Rata-rata Pengguna Dievaluasi per Fold", fontweight="bold", fontsize=10)
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_labels)
    ax2.set_ylabel("Jumlah Pengguna (maks. 943)")
    ax2.set_ylim(0, 1080)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("Dampak Ambang Rating terhadap Kepadatan Positif dan Cakupan Pengguna", fontweight="bold", fontsize=10.8)
    fig.tight_layout()
    p6 = output_dir / "threshold_user_coverage.png"
    fig.savefig(p6)
    plt.close(fig)
    chart_paths["chart_threshold_coverage"] = p6

    return chart_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Jalankan eksperimen Fase 03 LAYAR: 5x3 Nested CV (EASE & Item-KNN), "
            "perbandingan 5 konfigurasi (K=5, 10, 20), dan sensitivitas ambang rating (>=3, 4, 5)."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE03_DIR)
    parser.add_argument("--phase02-dir", type=Path, default=DEFAULT_PHASE02_DIR)
    parser.add_argument("--force", action="store_true", help="Abaikan checkpoint dan hitung ulang seluruh fold.")
    args = parser.parse_args()

    dataset = load_movielens_100k(args.raw_dir)
    result = run_phase03_experiment(
        dataset=dataset,
        output_dir=args.output_dir,
        phase02_dir=args.phase02_dir,
        force_recompute=args.force,
    )
    exported = export_phase03_outputs(result, output_dir=args.output_dir)

    print(
        json.dumps(
            {
                "exported_files_count": len(exported),
                "validation": result["experiment_validation"],
                "parameter_stability": result["parameter_stability"],
                "baseline_regression_status": result["baseline_regression"]["status"],
                "runtime_summary": result["runtime_summary"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
