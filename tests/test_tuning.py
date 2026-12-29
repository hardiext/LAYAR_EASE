"""Unit, leakage, and regression tests for Phase 03 nested CV & sensitivity (ml/tuning.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ml.config import DEFAULT_RESULTS_DIR
from ml.data import CleanDataset, RatingRecord, clean_and_deduplicate
from ml.evaluate import create_stratified_user_folds
from ml.item_knn import compute_item_cosine_similarity, fit_item_knn
from ml.model import fit_ease
from ml.tuning import (
    EXPECTED_MOVIELENS_OUTER_FOLD_HASH,
    export_phase03_outputs,
    fit_ease_from_gram,
    prune_similarity_top_neighbors,
    run_inner_cv_for_outer_fold,
    run_phase03_experiment,
    select_best_candidate,
)


def _build_synthetic_phase03_dataset() -> CleanDataset:
    """Build deterministic dataset with ratings 1..5 across 12 users and 24 movies."""
    raw_items = [
        {
            "item_id": i,
            "raw_title": f"Movie {i} (1995)",
            "release_date": "01-Jan-1995",
            "imdb_url": "",
            "genres": ["Drama"],
        }
        for i in range(1, 25)
    ]
    raw_ratings: list[tuple[int, int, int, int]] = []
    for u in range(1, 12):
        for offset in range(18):
            mid = ((u * 2 + offset) % 24) + 1
            if offset < 5:
                rating = 5
            elif offset < 10:
                rating = 4
            elif offset < 14:
                rating = 3
            else:
                rating = 2
            raw_ratings.append((u, mid, rating, 1000 + offset))
    # User 12 has only ratings 3 and 2 (eligible at threshold 3, excluded at 4 and 5!)
    for m in range(1, 11):
        rating = 3 if m <= 6 else 2
        raw_ratings.append((12, m, rating, 2000 + m))
    return clean_and_deduplicate(raw_items, raw_ratings, ["unknown", "Drama"])


def test_reused_gram_and_similarity_helpers_match_original_implementations() -> None:
    """Verify fast inner-fold reuse helpers are mathematically identical to ml.model & ml.item_knn."""
    rng = np.random.default_rng(7)
    X = (rng.random((20, 12)) > 0.6).astype(np.float64)
    item_ids = np.arange(101, 113, dtype=np.int64)

    B_orig = fit_ease(X, reg=50.0)
    B_fast = fit_ease_from_gram(X.T @ X, reg=50.0)
    assert np.allclose(B_orig, B_fast, rtol=0.0, atol=1e-13)

    W_orig = fit_item_knn(X, item_ids=item_ids, neighbor_count=5)
    S = compute_item_cosine_similarity(X)
    W_fast = prune_similarity_top_neighbors(S, item_ids=item_ids, neighbor_count=5)
    assert np.array_equal(W_orig, W_fast)


def test_parameter_selection_and_deterministic_tie_breaking() -> None:
    """Verify highest score wins and ties within 1e-12 select the smaller hyperparameter."""
    best, score = select_best_candidate({10.0: 0.31, 50.0: 0.35, 100.0: 0.34})
    assert best == 50.0 and math.isclose(score, 0.35)

    # Tie within 1e-12 between 50.0 and 200.0 -> smaller (50.0) MUST win
    best_tie, _ = select_best_candidate({10.0: 0.30, 50.0: 0.3500000000000, 200.0: 0.3500000000005})
    assert best_tie == 50.0

    best_n_tie, _ = select_best_candidate({10: 0.25, 20: 0.30, 60: 0.30 + 5e-13})
    assert best_n_tie == 20


def test_outer_test_rating_mutation_does_not_affect_inner_selection() -> None:
    """Critical anti-leakage test: changing outer test ratings with frozen folds cannot change inner selection."""
    ds = _build_synthetic_phase03_dataset()
    outer_folds = create_stratified_user_folds(ds.ratings, n_folds=5, seed=42, positive_threshold=4)

    outer_train = [r for idx, f in enumerate(outer_folds) if idx != 0 for r in f]
    outer_test = outer_folds[0]
    outer_test_pairs = {(r.user_id, r.movie_id) for r in outer_test}

    res_orig = run_inner_cv_for_outer_fold(
        dataset=ds,
        outer_train=outer_train,
        outer_test_pairs=outer_test_pairs,
        outer_fold_num=1,
        ease_lambdas=(10.0, 50.0, 100.0),
        knn_neighbors=(5, 10, 20),
        inner_n_folds=3,
        seed=42,
    )

    # Mutate ALL outer test ratings (invert 5->1, 4->1, 2->5, 3->5) while keeping frozen fold membership
    mutated_test = [
        RatingRecord(
            user_id=r.user_id,
            movie_id=r.movie_id,
            rating=1 if r.rating >= 4 else 5,
            timestamp=r.timestamp,
            original_item_id=r.original_item_id,
        )
        for r in outer_test
    ]
    mutated_all_ratings = sorted(outer_train + mutated_test, key=lambda r: (r.user_id, r.movie_id))
    ds_mutated = CleanDataset(
        movies=ds.movies,
        ratings=mutated_all_ratings,
        original_to_canonical_id=ds.original_to_canonical_id,
        genre_names=ds.genre_names,
        stats=ds.stats,
        input_hashes=ds.input_hashes,
        user_ids=ds.user_ids,
        item_ids=ds.item_ids,
        user_id_to_idx=ds.user_id_to_idx,
        item_id_to_idx=ds.item_id_to_idx,
        X=ds.X,
        seen=ds.seen,
    )

    res_mutated = run_inner_cv_for_outer_fold(
        dataset=ds_mutated,
        outer_train=outer_train,
        outer_test_pairs=outer_test_pairs,
        outer_fold_num=1,
        ease_lambdas=(10.0, 50.0, 100.0),
        knn_neighbors=(5, 10, 20),
        inner_n_folds=3,
        seed=42,
    )

    assert res_orig["selected_lambda"] == res_mutated["selected_lambda"]
    assert res_orig["selected_neighbors"] == res_mutated["selected_neighbors"]
    assert res_orig["inner_fold_hash"]["combined_sha256"] == res_mutated["inner_fold_hash"]["combined_sha256"]
    assert res_orig["ease_mean_inner_ndcg_at_10"] == res_mutated["ease_mean_inner_ndcg_at_10"]
    assert res_orig["itemknn_mean_inner_ndcg_at_10"] == res_mutated["itemknn_mean_inner_ndcg_at_10"]


def test_phase03_full_pipeline_synthetic_outputs_thresholds_and_resume(tmp_path: Path) -> None:
    """Verify full Phase 03 pipeline, threshold intersection, 22 output files, determinism, and checkpoint resume."""
    ds = _build_synthetic_phase03_dataset()
    out_dir = tmp_path / "phase03"

    res1 = run_phase03_experiment(
        dataset=ds,
        output_dir=out_dir,
        phase02_dir=tmp_path / "no_p2",
        baseline_summary_path=None,
        ease_lambdas=(10.0, 100.0),
        knn_neighbors=(5, 10),
        fixed_lambda=100.0,
        fixed_neighbors=10,
        outer_n_folds=3,
        inner_n_folds=2,
        seed=42,
        k_values=(5, 10),
        thresholds=(3, 4, 5),
        expected_outer_fold_hash=None,
        use_checkpoints=True,
        force_recompute=False,
    )
    exported = export_phase03_outputs(res1, output_dir=out_dir)

    # Verify all 16 JSON/CSV + 6 PNG outputs exist and are non-empty
    expected_files = (
        "experiment_config.json",
        "environment.json",
        "outer_fold_validation.json",
        "inner_fold_hashes.json",
        "ease_inner_results.csv",
        "itemknn_inner_results.csv",
        "selected_parameters.csv",
        "outer_metrics_per_fold.csv",
        "comparison_summary.csv",
        "threshold_sensitivity.csv",
        "threshold_common_users.csv",
        "parameter_stability.json",
        "leakage_validation.json",
        "baseline_regression.json",
        "runtime_summary.json",
        "experiment_validation.json",
        "ease_lambda_validation.png",
        "itemknn_neighbor_validation.png",
        "selected_parameters_per_fold.png",
        "fixed_vs_tuned_comparison.png",
        "threshold_sensitivity.png",
        "threshold_user_coverage.png",
    )
    assert len(exported) == len(expected_files)
    for fname in expected_files:
        p = out_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Phase 03 output: {fname}"

    # Verify Analysis B (common users intersection) <= Analysis A (all eligible users) per threshold
    all_by_t = {r["threshold"]: r["evaluated_users_total_pairs"] for r in res1["threshold_sensitivity"] if r["algorithm"] == "ease_fixed"}
    com_by_t = {r["threshold"]: r["evaluated_users_total_pairs"] for r in res1["threshold_common_users"] if r["algorithm"] == "ease_fixed"}
    assert com_by_t[3] == com_by_t[4] == com_by_t[5]
    for t in (3, 4, 5):
        assert com_by_t[t] <= all_by_t[t]
    # User 12 is eligible at threshold 3 only, so threshold 3 MUST have strictly more pairs than threshold 5
    assert all_by_t[3] > all_by_t[5]

    # Resume from checkpoints: must produce identical numerical summary and report all folds resumed
    res_resumed = run_phase03_experiment(
        dataset=ds,
        output_dir=out_dir,
        phase02_dir=tmp_path / "no_p2",
        baseline_summary_path=None,
        ease_lambdas=(10.0, 100.0),
        knn_neighbors=(5, 10),
        fixed_lambda=100.0,
        fixed_neighbors=10,
        outer_n_folds=3,
        inner_n_folds=2,
        seed=42,
        k_values=(5, 10),
        thresholds=(3, 4, 5),
        expected_outer_fold_hash=None,
        use_checkpoints=True,
        force_recompute=False,
    )
    assert res_resumed["runtime_summary"]["resumed_outer_folds"] == [1, 2, 3]
    assert res_resumed["comparison_summary"] == res1["comparison_summary"]
    assert res_resumed["selected_parameters"] == res1["selected_parameters"]


def test_phase03_movielens_artifacts_validation_and_baseline_parity() -> None:
    """Verify actual MovieLens Phase 03 outputs when present (outer hash, 90/90/60/300 coverage, baseline parity)."""
    p3_dir = DEFAULT_RESULTS_DIR / "eksperimen" / "phase03"
    val_path = p3_dir / "experiment_validation.json"
    if not val_path.exists():
        pytest.skip("Phase 03 outputs not generated yet.")

    val = json.loads(val_path.read_text(encoding="utf-8"))
    outer_val = json.loads((p3_dir / "outer_fold_validation.json").read_text(encoding="utf-8"))
    reg = json.loads((p3_dir / "baseline_regression.json").read_text(encoding="utf-8"))

    assert val["status"] == "PASS"
    assert outer_val["actual_sha256"] == EXPECTED_MOVIELENS_OUTER_FOLD_HASH
    assert outer_val["hash_matched"] is True
    assert val["coverage"]["actual_ease_inner_evaluations"] == 90
    assert val["coverage"]["actual_itemknn_inner_evaluations"] == 90
    assert val["coverage"]["actual_comparison_aggregate_combinations"] == 60
    assert val["coverage"]["actual_outer_fold_metric_values"] == 300
    assert reg["status"] == "PASS"
    assert reg["all_match_full_precision"] is True
