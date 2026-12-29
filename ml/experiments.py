"""Phase 02 Multi-K (K=5, 10, 20) & Personalized Baseline (Item-KNN) Experiment Runner.

Preserves ml/evaluate.py and original hasil/ artifacts untouched.
Exports all Phase 02 outputs and charts to hasil/eksperimen/phase02/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import time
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
    PDF_REFERENCE_METRICS,
    POSITIVE_THRESHOLD,
)
from ml.data import CleanDataset, RatingRecord, build_interaction_matrices, load_movielens_100k
from ml.evaluate import compute_ranking_metrics, create_stratified_user_folds
from ml.item_knn import ITEM_KNN_DEFAULT_NEIGHBORS, fit_item_knn, score_item_knn_user
from ml.model import fit_ease, fit_most_popular, rank_candidates, score_ease_user

DEFAULT_PHASE02_DIR = DEFAULT_RESULTS_DIR / "eksperimen" / "phase02"
PHASE02_K_VALUES: tuple[int, ...] = (5, 10, 20)
PHASE02_ALGORITHMS: tuple[str, ...] = ("most_popular", "item_knn", "ease")
PHASE02_METRICS: tuple[str, ...] = ("precision", "recall", "ndcg", "hit_rate")

ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    "most_popular": "MostPopular",
    "item_knn": "Item-KNN (cosine, N=40)",
    "ease": "EASE (λ=100)",
}

ALGORITHM_COLORS: dict[str, str] = {
    "most_popular": "#6B7280",
    "item_knn": "#D97706",
    "ease": "#14594A",
}

BASELINE_FULL_PRECISION_TOLERANCE: float = 1e-12


def compute_fold_assignment_hash(folds: list[list[RatingRecord]]) -> dict:
    """Compute deterministic SHA-256 hashes of ordered per-fold and combined fold assignments."""
    per_fold_info: list[dict] = []
    combined_hasher = hashlib.sha256()

    for fold_idx, fold_recs in enumerate(folds, start=1):
        ordered = sorted(fold_recs, key=lambda r: (r.user_id, r.movie_id, r.rating, r.timestamp))
        fold_hasher = hashlib.sha256()
        pos_count = 0
        for rec in ordered:
            line = f"{fold_idx}|{rec.user_id}|{rec.movie_id}|{rec.rating}|{rec.timestamp}\n"
            encoded = line.encode("utf-8")
            fold_hasher.update(encoded)
            combined_hasher.update(encoded)
            if rec.rating >= POSITIVE_THRESHOLD:
                pos_count += 1
        per_fold_info.append(
            {
                "fold": fold_idx,
                "test_ratings": len(ordered),
                "test_positives": pos_count,
                "sha256": fold_hasher.hexdigest(),
            }
        )

    return {
        "algorithm": "sha256",
        "format": "fold|user_id|movie_id|rating|timestamp (sorted ascending per fold)",
        "n_folds": len(folds),
        "total_assigned_ratings": sum(item["test_ratings"] for item in per_fold_info),
        "combined_sha256": combined_hasher.hexdigest(),
        "folds": per_fold_info,
    }


def run_phase02_experiment(
    dataset: CleanDataset,
    lambda_reg: float = LAMBDA_REG,
    item_knn_neighbors: int = ITEM_KNN_DEFAULT_NEIGHBORS,
    n_folds: int = NUM_FOLDS,
    seed: int = EVAL_SEED,
    k_values: tuple[int, ...] = PHASE02_K_VALUES,
    baseline_summary_path: Path | None = None,
) -> dict:
    """Run controlled 5-fold Multi-K experiment comparing MostPopular, Item-KNN, and EASE."""
    t_total_start = time.perf_counter()

    sorted_k = tuple(sorted(set(k_values)))
    if not sorted_k or sorted_k[0] <= 0:
        raise ValueError(f"k_values must contain positive integers, got {k_values}.")
    max_k = sorted_k[-1]

    t_split_start = time.perf_counter()
    folds = create_stratified_user_folds(
        dataset.ratings,
        n_folds=n_folds,
        seed=seed,
        positive_threshold=POSITIVE_THRESHOLD,
    )
    fold_hash_payload = compute_fold_assignment_hash(folds)
    split_seconds = time.perf_counter() - t_split_start

    all_user_ids = dataset.user_ids.tolist()
    total_users = len(all_user_ids)

    metrics_per_fold_rows: list[dict] = []
    metrics_per_user_rows: list[dict] = []
    fold_timings: list[dict] = []

    # Accumulate fold-level means for aggregation: (algorithm, k) -> list of fold metric dicts
    fold_means_by_key: dict[tuple[str, int], list[dict[str, float]]] = {
        (alg, k): [] for alg in PHASE02_ALGORITHMS for k in sorted_k
    }

    # Audit counters
    fallback_counts: dict[str, int] = {"ease": 0, "item_knn": 0, "most_popular": 0}
    item_knn_all_zero_eligible_pairs = 0
    prefix_checks_passed = 0
    monotonicity_checks_passed = 0
    total_evaluated_pairs = 0
    fold_user_counts: list[dict] = []

    for fold_idx in range(n_folds):
        t_fold_start = time.perf_counter()
        fold_num = fold_idx + 1
        test_ratings = folds[fold_idx]
        train_ratings = [
            rec for idx, f in enumerate(folds) if idx != fold_idx for rec in f
        ]

        # Anti-leakage invariant 1: strict disjointness & exact partition
        train_pairs = {(r.user_id, r.movie_id) for r in train_ratings}
        test_pairs = {(r.user_id, r.movie_id) for r in test_ratings}
        assert train_pairs.isdisjoint(test_pairs), f"Fold {fold_num}: train and test overlap!"
        assert len(train_pairs) + len(test_pairs) == len(dataset.ratings), (
            f"Fold {fold_num}: train + test != total clean ratings!"
        )

        # Build training matrices strictly from train_ratings
        t_mat_start = time.perf_counter()
        X_train, seen_train = build_interaction_matrices(
            train_ratings,
            user_id_to_idx=dataset.user_id_to_idx,
            item_id_to_idx=dataset.item_id_to_idx,
            positive_threshold=POSITIVE_THRESHOLD,
        )
        mat_seconds = time.perf_counter() - t_mat_start

        # Anti-leakage invariant 2: held-out test items MUST NOT appear in seen_train
        test_pos_by_user: dict[int, set[int]] = {}
        test_all_by_user: dict[int, set[int]] = {}
        for rec in test_ratings:
            test_all_by_user.setdefault(rec.user_id, set()).add(rec.movie_id)
            if rec.rating >= POSITIVE_THRESHOLD:
                test_pos_by_user.setdefault(rec.user_id, set()).add(rec.movie_id)

        for uid, test_mids in test_all_by_user.items():
            u_idx = dataset.user_id_to_idx[uid]
            for mid in test_mids:
                i_idx = dataset.item_id_to_idx[mid]
                assert not seen_train[u_idx, i_idx], (
                    f"Fold {fold_num}: test item ({uid}, {mid}) leaked into seen_train!"
                )

        # Fit all three models strictly on X_train
        t_ease_start = time.perf_counter()
        B_fold = fit_ease(X_train, reg=lambda_reg)
        ease_fit_seconds = time.perf_counter() - t_ease_start
        assert np.all(np.diag(B_fold) == 0.0), f"Fold {fold_num}: diag(B) != 0"
        assert np.all(np.isfinite(B_fold)), f"Fold {fold_num}: non-finite values in B"

        t_knn_start = time.perf_counter()
        W_knn_fold = fit_item_knn(
            X_train,
            item_ids=dataset.item_ids,
            neighbor_count=item_knn_neighbors,
        )
        knn_fit_seconds = time.perf_counter() - t_knn_start
        assert np.all(np.diag(W_knn_fold) == 0.0), f"Fold {fold_num}: diag(W_knn) != 0"
        assert np.all(np.isfinite(W_knn_fold)), f"Fold {fold_num}: non-finite values in W_knn"

        t_pop_start = time.perf_counter()
        pop_fold = fit_most_popular(X_train)
        pop_scores = pop_fold.astype(np.float64)
        pop_fit_seconds = time.perf_counter() - t_pop_start
        assert np.all(np.isfinite(pop_scores)), f"Fold {fold_num}: non-finite values in popularity"

        # Per-fold metric accumulators: (alg, k) -> dict of metric lists
        fold_user_metrics: dict[tuple[str, int], dict[str, list[float]]] = {
            (alg, k): {m: [] for m in PHASE02_METRICS}
            for alg in PHASE02_ALGORITHMS
            for k in sorted_k
        }

        t_eval_start = time.perf_counter()
        evaluated_users = 0
        excluded_users = 0

        for uid in all_user_ids:
            test_pos = test_pos_by_user.get(uid)
            if not test_pos:
                excluded_users += 1
                continue

            evaluated_users += 1
            total_evaluated_pairs += 1
            u_idx = dataset.user_id_to_idx[uid]
            user_seen_train = seen_train[u_idx]
            user_x_train = X_train[u_idx]
            train_pos_count = int(np.sum(user_x_train > 0.0))
            available_candidates = int(np.sum(~user_seen_train))

            # Score all three algorithms (finite check strictly before masking)
            if train_pos_count > 0:
                ease_scores = score_ease_user(user_x_train, B_fold)
                knn_scores = score_item_knn_user(user_x_train, W_knn_fold)
                assert np.all(np.isfinite(ease_scores))
                assert np.all(np.isfinite(knn_scores))
                if not np.any(knn_scores[~user_seen_train] > 0.0):
                    item_knn_all_zero_eligible_pairs += 1
                used_fallback = False
            else:
                ease_scores = pop_scores
                knn_scores = pop_scores
                fallback_counts["ease"] += 1
                fallback_counts["item_knn"] += 1
                used_fallback = True

            scores_by_alg = {
                "most_popular": pop_scores,
                "item_knn": knn_scores,
                "ease": ease_scores,
            }

            # Generate Top-max_k (20) ONCE per algorithm and extract slices for K=5, 10, 20
            expected_max_len = min(max_k, available_candidates)
            for alg in PHASE02_ALGORITHMS:
                ranked_idx = rank_candidates(
                    scores_by_alg[alg],
                    user_seen_train,
                    dataset.item_ids,
                    top_k=max_k,
                )
                assert ranked_idx.size == expected_max_len
                # Ensure zero previously rated training items appear in recommendations
                assert not np.any(user_seen_train[ranked_idx]), (
                    f"Fold {fold_num}, user {uid}, alg {alg}: rated training item leaked into Top-{max_k}!"
                )
                top_max_ids = [int(dataset.item_ids[i]) for i in ranked_idx]
                assert len(set(top_max_ids)) == len(top_max_ids), "Duplicate movie IDs in ranking!"

                # Extract prefixes and explicitly assert prefix invariant
                slices_by_k = {k: top_max_ids[:k] for k in sorted_k}
                for k_small, k_large in itertools.pairwise(sorted_k):
                    assert slices_by_k[k_small] == slices_by_k[k_large][:k_small], (
                        f"Prefix invariant failed for K={k_small} vs K={k_large}!"
                    )
                    prefix_checks_passed += 1

                # Compute metrics across K and verify Recall & Hit Rate monotonicity
                metrics_by_k = {}
                for k in sorted_k:
                    m = compute_ranking_metrics(slices_by_k[k], test_pos, k=k)
                    metrics_by_k[k] = m
                    fold_user_metrics[(alg, k)]["precision"].append(m.precision)
                    fold_user_metrics[(alg, k)]["recall"].append(m.recall)
                    fold_user_metrics[(alg, k)]["ndcg"].append(m.ndcg)
                    fold_user_metrics[(alg, k)]["hit_rate"].append(m.hit_rate)

                    metrics_per_user_rows.append(
                        {
                            "fold": fold_num,
                            "user_id": uid,
                            "algorithm": alg,
                            "k": k,
                            "train_positives": train_pos_count,
                            "test_positives": len(test_pos),
                            "used_cold_start_fallback": used_fallback if alg != "most_popular" else False,
                            "hits": m.hits,
                            "precision": m.precision,
                            "recall": m.recall,
                            "ndcg": m.ndcg,
                            "hit_rate": m.hit_rate,
                        }
                    )

                for k_small, k_large in itertools.pairwise(sorted_k):
                    assert metrics_by_k[k_large].recall >= metrics_by_k[k_small].recall - 1e-15, (
                        f"Recall decreased with larger K for user {uid}, alg {alg}!"
                    )
                    assert metrics_by_k[k_large].hit_rate >= metrics_by_k[k_small].hit_rate - 1e-15, (
                        f"Hit Rate decreased with larger K for user {uid}, alg {alg}!"
                    )
                    monotonicity_checks_passed += 1

        eval_seconds = time.perf_counter() - t_eval_start
        fold_total_seconds = time.perf_counter() - t_fold_start
        assert evaluated_users + excluded_users == total_users

        test_positives_total = sum(1 for r in test_ratings if r.rating >= POSITIVE_THRESHOLD)
        fold_user_counts.append(
            {
                "fold": fold_num,
                "train_ratings": len(train_ratings),
                "test_ratings": len(test_ratings),
                "test_positives": test_positives_total,
                "evaluated_users": evaluated_users,
                "excluded_users": excluded_users,
            }
        )

        # Record fold-level arithmetic means across eligible users
        for alg in PHASE02_ALGORITHMS:
            for k in sorted_k:
                acc = fold_user_metrics[(alg, k)]
                fold_mean = {m: float(np.mean(acc[m])) for m in PHASE02_METRICS}
                fold_means_by_key[(alg, k)].append(fold_mean)
                metrics_per_fold_rows.append(
                    {
                        "fold": fold_num,
                        "algorithm": alg,
                        "k": k,
                        "train_ratings": len(train_ratings),
                        "test_ratings": len(test_ratings),
                        "test_positives": test_positives_total,
                        "evaluated_users": evaluated_users,
                        "excluded_users": excluded_users,
                        "precision": fold_mean["precision"],
                        "recall": fold_mean["recall"],
                        "ndcg": fold_mean["ndcg"],
                        "hit_rate": fold_mean["hit_rate"],
                    }
                )

        fold_timings.append(
            {
                "fold": fold_num,
                "matrix_build_seconds": round(mat_seconds, 4),
                "ease_fit_seconds": round(ease_fit_seconds, 4),
                "item_knn_fit_seconds": round(knn_fit_seconds, 4),
                "most_popular_fit_seconds": round(pop_fit_seconds, 4),
                "ranking_and_eval_seconds": round(eval_seconds, 4),
                "fold_total_seconds": round(fold_total_seconds, 4),
            }
        )

    # Aggregate unweighted mean and sample std (ddof=1) across folds
    summary_lookup: dict[tuple[str, int, str], dict[str, float]] = {}
    metrics_summary_rows: list[dict] = []

    for alg in PHASE02_ALGORITHMS:
        for k in sorted_k:
            fold_list = fold_means_by_key[(alg, k)]
            row: dict = {
                "algorithm": alg,
                "algorithm_label": ALGORITHM_DISPLAY_NAMES[alg],
                "k": k,
                "n_folds": n_folds,
            }
            for m in PHASE02_METRICS:
                vals = np.array([f[m] for f in fold_list], dtype=np.float64)
                mean_val = float(np.mean(vals))
                std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                min_val = float(np.min(vals))
                max_val = float(np.max(vals))
                summary_lookup[(alg, k, m)] = {
                    "mean": mean_val,
                    "std": std_val,
                    "min": min_val,
                    "max": max_val,
                }
                row[f"{m}_mean"] = mean_val
                row[f"{m}_std"] = std_val
                row[f"{m}_min"] = min_val
                row[f"{m}_max"] = max_val
            metrics_summary_rows.append(row)

    # Baseline regression verification at K=10 (when 10 in sorted_k)
    baseline_regression = _build_baseline_regression(
        summary_lookup=summary_lookup,
        sorted_k=sorted_k,
        baseline_summary_path=baseline_summary_path,
    )

    total_seconds = time.perf_counter() - t_total_start

    experiment_config = {
        "phase": "02",
        "title": "Multi-K Evaluation and Personalized Baseline Comparison",
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "MovieLens 100K",
            "input_hashes": dataset.input_hashes,
            "cleaning_stats": asdict(dataset.stats),
        },
        "parameters": {
            "positive_threshold": POSITIVE_THRESHOLD,
            "ease_lambda_reg": float(lambda_reg),
            "item_knn_similarity": "cosine",
            "item_knn_neighbor_count": int(item_knn_neighbors),
            "item_knn_matrix_orientation": (
                "W shape (n_items, n_items), column j holds top-N positive neighbors of target item j; "
                "scores = X_user @ W"
            ),
            "item_knn_zero_score_policy": (
                "If train_pos_count == 0, fallback to MostPopular; "
                "if train_pos_count > 0 and all eligible unseen scores == 0.0, "
                "rank deterministically by canonical movie_id ascending."
            ),
            "n_folds": n_folds,
            "seed": seed,
            "rng": f"numpy.random.default_rng({seed})",
            "k_values": list(sorted_k),
            "algorithms": list(PHASE02_ALGORITHMS),
            "metrics": list(PHASE02_METRICS),
            "tie_break": "score descending, canonical movie_id ascending",
            "negative_sampling": False,
            "dtype": "float64",
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        },
    }

    expected_agg_combos = len(PHASE02_ALGORITHMS) * len(sorted_k) * len(PHASE02_METRICS)
    expected_fold_values = expected_agg_combos * n_folds
    actual_agg_combos = len(metrics_summary_rows) * len(PHASE02_METRICS)
    actual_fold_values = len(metrics_per_fold_rows) * len(PHASE02_METRICS)

    experiment_validation = {
        "status": "PASS"
        if (
            actual_agg_combos == expected_agg_combos
            and actual_fold_values == expected_fold_values
            and baseline_regression.get("status") in ("PASS", "NOT_APPLICABLE")
        )
        else "FAIL",
        "coverage": {
            "algorithms_count": len(PHASE02_ALGORITHMS),
            "k_values_count": len(sorted_k),
            "metrics_count": len(PHASE02_METRICS),
            "folds_count": n_folds,
            "expected_aggregate_combinations": expected_agg_combos,
            "actual_aggregate_combinations": actual_agg_combos,
            "expected_individual_fold_metric_values": expected_fold_values,
            "actual_individual_fold_metric_values": actual_fold_values,
        },
        "invariants": {
            "exact_fold_partition_and_disjoint_train_test": True,
            "no_test_items_in_seen_train": True,
            "identical_candidate_mask_all_algorithms": True,
            "identical_eligible_users_all_algorithms_and_k": True,
            "no_negative_sampling": True,
            "zero_diagonals_ease_and_item_knn": True,
            "prefix_checks_passed": prefix_checks_passed,
            "recall_and_hit_rate_monotonicity_checks_passed": monotonicity_checks_passed,
        },
        "population_and_fallback": {
            "total_evaluated_user_fold_pairs": total_evaluated_pairs,
            "cold_start_fallback_counts": fallback_counts,
            "item_knn_all_zero_eligible_pairs": item_knn_all_zero_eligible_pairs,
            "folds": fold_user_counts,
        },
        "baseline_regression_status": baseline_regression.get("status"),
    }

    runtime_summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": round(total_seconds, 4),
        "fold_split_and_hash_seconds": round(split_seconds, 4),
        "per_fold_timings": fold_timings,
        "environment": experiment_config["environment"],
    }

    return {
        "experiment_config": experiment_config,
        "fold_assignment_hash": fold_hash_payload,
        "metrics_per_fold": metrics_per_fold_rows,
        "metrics_summary": metrics_summary_rows,
        "metrics_per_user": metrics_per_user_rows,
        "baseline_regression": baseline_regression,
        "runtime_summary": runtime_summary,
        "experiment_validation": experiment_validation,
        "summary_lookup": summary_lookup,
    }


def _build_baseline_regression(
    summary_lookup: dict[tuple[str, int, str], dict[str, float]],
    sorted_k: tuple[int, ...],
    baseline_summary_path: Path | None,
) -> dict:
    """Compare actual EASE@10 and MostPopular@10 against saved hasil/ringkasan.json and 4dp refs."""
    if 10 not in sorted_k:
        return {
            "status": "NOT_APPLICABLE",
            "reason": "K=10 was not included in k_values.",
        }

    saved_baseline: dict | None = None
    if baseline_summary_path is not None and baseline_summary_path.exists():
        saved_baseline = json.loads(baseline_summary_path.read_text(encoding="utf-8"))

    metric_to_baseline_key = {
        "precision": "precision_at_10",
        "recall": "recall_at_10",
        "ndcg": "ndcg_at_10",
        "hit_rate": "hit_rate_at_10",
    }

    comparisons: dict[str, dict] = {}
    all_4dp_match = True
    all_saved_match = True if saved_baseline is not None else None

    for alg in ("ease", "most_popular"):
        comparisons[alg] = {}
        for m, base_key in metric_to_baseline_key.items():
            actual_mean = summary_lookup[(alg, 10, m)]["mean"]
            actual_std = summary_lookup[(alg, 10, m)]["std"]
            pdf_ref = PDF_REFERENCE_METRICS[alg][base_key]
            match_4dp = round(actual_mean, 4) == round(pdf_ref, 4)
            if not match_4dp:
                all_4dp_match = False

            entry: dict = {
                "actual_mean": actual_mean,
                "actual_std": actual_std,
                "actual_mean_4dp": round(actual_mean, 4),
                "historical_reference_4dp": pdf_ref,
                "delta_vs_historical": actual_mean - pdf_ref,
                "match_4dp": match_4dp,
            }

            if saved_baseline is not None:
                saved_mean = float(saved_baseline["models"][alg][base_key]["mean"])
                saved_std = float(saved_baseline["models"][alg][base_key]["std"])
                delta_saved = actual_mean - saved_mean
                delta_std = actual_std - saved_std
                match_saved = math.isclose(
                    actual_mean, saved_mean, rel_tol=0.0, abs_tol=BASELINE_FULL_PRECISION_TOLERANCE
                ) and math.isclose(
                    actual_std, saved_std, rel_tol=0.0, abs_tol=BASELINE_FULL_PRECISION_TOLERANCE
                )
                if not match_saved:
                    all_saved_match = False
                entry.update(
                    {
                        "saved_hasil_mean": saved_mean,
                        "saved_hasil_std": saved_std,
                        "delta_vs_saved_hasil_mean": delta_saved,
                        "delta_vs_saved_hasil_std": delta_std,
                        "match_saved_full_precision": match_saved,
                    }
                )
            comparisons[alg][base_key] = entry

    passed = all_4dp_match and (all_saved_match is not False)
    return {
        "status": "PASS" if passed else "FAIL",
        "tolerance_full_precision": BASELINE_FULL_PRECISION_TOLERANCE,
        "saved_baseline_path": str(baseline_summary_path) if saved_baseline is not None else None,
        "all_match_4dp": all_4dp_match,
        "all_match_saved_full_precision": all_saved_match,
        "comparisons": comparisons,
    }


def export_phase02_outputs(result: dict, output_dir: Path = DEFAULT_PHASE02_DIR) -> dict[str, Path]:
    """Write all Phase 02 JSON, CSV, and matplotlib PNG outputs to hasil/eksperimen/phase02/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    json_artifacts = (
        ("experiment_config", "experiment_config.json"),
        ("fold_assignment_hash", "fold_assignment_hash.json"),
        ("baseline_regression", "baseline_regression.json"),
        ("runtime_summary", "runtime_summary.json"),
        ("experiment_validation", "experiment_validation.json"),
    )
    for key, filename in json_artifacts:
        path = output_dir / filename
        path.write_text(
            json.dumps(result[key], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        exported[key] = path

    csv_artifacts = (
        ("metrics_per_fold", "metrics_per_fold.csv"),
        ("metrics_summary", "metrics_summary.csv"),
        ("metrics_per_user", "metrics_per_user.csv"),
    )
    for key, filename in csv_artifacts:
        rows = result[key]
        path = output_dir / filename
        if rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        exported[key] = path

    chart_paths = _generate_phase02_charts(result, output_dir)
    exported.update(chart_paths)
    return exported


def _generate_phase02_charts(result: dict, output_dir: Path) -> dict[str, Path]:
    """Generate 5 publication-grade academic charts with consistent colors, honest scales, and SD."""
    summary_lookup: dict[tuple[str, int, str], dict[str, float]] = result["summary_lookup"]
    k_values: list[int] = result["experiment_config"]["parameters"]["k_values"]
    chart_paths: dict[str, Path] = {}

    metric_specs = (
        ("precision", "Precision@K", "precision_comparison.png", 0.45),
        ("recall", "Recall@K", "recall_comparison.png", 0.50),
        ("ndcg", "nDCG@K", "ndcg_comparison.png", 0.50),
        ("hit_rate", "Hit Rate@K", "hit_rate_comparison.png", 1.05),
    )

    x_pos = np.arange(len(k_values), dtype=np.float64)
    k_labels = [f"K = {k}" for k in k_values]

    for metric_key, metric_label, filename, default_ylim in metric_specs:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=180)
        fig.patch.set_facecolor("#FAF8F4")
        ax.set_facecolor("#FAF8F4")

        max_val = 0.0
        for alg in PHASE02_ALGORITHMS:
            means = [summary_lookup[(alg, k, metric_key)]["mean"] for k in k_values]
            stds = [summary_lookup[(alg, k, metric_key)]["std"] for k in k_values]
            max_val = max(max_val, max(m + s for m, s in zip(means, stds)))
            ax.errorbar(
                x_pos,
                means,
                yerr=stds,
                marker="o",
                linewidth=2.2,
                markersize=6.5,
                capsize=4,
                label=ALGORITHM_DISPLAY_NAMES[alg],
                color=ALGORITHM_COLORS[alg],
            )
            y_off = -13 if alg == "item_knn" else 8
            v_align = "top" if alg == "item_knn" else "bottom"
            for xi, mv in zip(x_pos, means):
                ax.annotate(
                    f"{mv:.4f}",
                    xy=(xi, mv),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va=v_align,
                    fontsize=8.0,
                    color=ALGORITHM_COLORS[alg],
                    fontweight="bold",
                )

        y_top = min(1.08, max(default_ylim, max_val * 1.18))
        ax.set_title(
            f"Perbandingan {metric_label} pada K = 5, 10, 20 (Rata-rata 5-Fold ± SD Sampel)",
            fontweight="bold",
            fontsize=11,
            pad=12,
        )
        ax.set_xlabel("Panjang Daftar Rekomendasi (K)")
        ax.set_ylabel(f"{metric_label} (Skala 0–1)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(k_labels)
        ax.set_ylim(0.0, y_top)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()

        out_path = output_dir / filename
        fig.savefig(out_path)
        plt.close(fig)
        chart_paths[f"chart_{metric_key}"] = out_path

    # Chart 5: Grouped bar comparison at Top-10
    if 10 in k_values:
        fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=180)
        fig.patch.set_facecolor("#FAF8F4")
        ax.set_facecolor("#FAF8F4")

        m_labels = ["Precision@10", "Recall@10", "nDCG@10", "Hit Rate@10"]
        x_m = np.arange(len(PHASE02_METRICS), dtype=np.float64)
        width = 0.25
        offsets = (-width, 0.0, width)

        for alg, offset in zip(PHASE02_ALGORITHMS, offsets):
            means = [summary_lookup[(alg, 10, m)]["mean"] for m in PHASE02_METRICS]
            stds = [summary_lookup[(alg, 10, m)]["std"] for m in PHASE02_METRICS]
            bars = ax.bar(
                x_m + offset,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=ALGORITHM_DISPLAY_NAMES[alg],
                color=ALGORITHM_COLORS[alg],
            )
            for bar, mv in zip(bars, means):
                ax.annotate(
                    f"{mv:.4f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, mv),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )

        ax.set_title(
            "Perbandingan 3 Algoritma pada Top-10 (Rata-rata 5-Fold ± SD Sampel, ddof=1)",
            fontweight="bold",
            fontsize=11,
            pad=12,
        )
        ax.set_ylabel("Skor Metrik (Skala 0–1)")
        ax.set_xticks(x_m)
        ax.set_xticklabels(m_labels)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()

        top10_path = output_dir / "algorithm_comparison_top10.png"
        fig.savefig(top10_path)
        plt.close(fig)
        chart_paths["chart_top10"] = top10_path

    return chart_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Jalankan eksperimen Fase 02 LAYAR: evaluasi 5-fold Multi-K (K=5, 10, 20) "
            "untuk MostPopular, Item-KNN (cosine, N=40), dan EASE (λ=100)."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE02_DIR)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "ringkasan.json",
    )
    parser.add_argument("--lambda-reg", type=float, default=LAMBDA_REG)
    parser.add_argument("--neighbors", type=int, default=ITEM_KNN_DEFAULT_NEIGHBORS)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    args = parser.parse_args()

    dataset = load_movielens_100k(args.raw_dir)
    result = run_phase02_experiment(
        dataset=dataset,
        lambda_reg=args.lambda_reg,
        item_knn_neighbors=args.neighbors,
        n_folds=NUM_FOLDS,
        seed=args.seed,
        k_values=PHASE02_K_VALUES,
        baseline_summary_path=args.baseline_summary,
    )
    exported = export_phase02_outputs(result, output_dir=args.output_dir)

    print(
        json.dumps(
            {
                "exported_files": {k: str(v) for k, v in exported.items()},
                "validation": result["experiment_validation"],
                "baseline_regression": result["baseline_regression"],
                "runtime_summary": result["runtime_summary"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
