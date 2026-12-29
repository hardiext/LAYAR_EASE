"""Automated tests for Phase 02 Multi-K evaluation, anti-leakage, outputs, and baseline regression."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from ml.config import DEFAULT_RAW_DATA_DIR, DEFAULT_RESULTS_DIR
from ml.data import CleanDataset, clean_and_deduplicate, load_movielens_100k
from ml.evaluate import compute_ranking_metrics
from ml.experiments import (
    export_phase02_outputs,
    run_phase02_experiment,
)


def _build_synthetic_dataset() -> CleanDataset:
    """Build a small deterministic dataset with 10 users (1 cold-start, 1 zero-positive) and 30 movies."""
    raw_items = [
        {
            "item_id": i,
            "raw_title": f"Film {i} (1995)",
            "release_date": "01-Jan-1995",
            "imdb_url": "",
            "genres": ["Drama"],
        }
        for i in range(1, 31)
    ]
    raw_ratings: list[tuple[int, int, int, int]] = []
    # Users 1..8: 15 ratings each (10 positive, 5 non-positive) with overlapping taste patterns
    for u in range(1, 9):
        for offset in range(15):
            mid = ((u * 2 + offset) % 30) + 1
            rating = 5 if offset < 10 else 2
            raw_ratings.append((u, mid, rating, 1000 + offset))
    # User 9: ONLY 1 positive rating (so in 1 fold it has 0 train positives -> cold-start fallback!)
    raw_ratings.append((9, 1, 5, 2001))
    for m in range(2, 7):
        raw_ratings.append((9, m, 2, 2000 + m))
    # User 10: ZERO positive ratings (must be excluded from evaluation in all folds)
    for m in range(1, 7):
        raw_ratings.append((10, m, 2, 3000 + m))

    return clean_and_deduplicate(raw_items, raw_ratings, ["unknown", "Drama"])


def test_metrics_across_k5_k10_k20_manual_and_monotonicity() -> None:
    """Verify manual Precision, Recall, nDCG, Hit Rate across K=5, 10, 20 and monotonicity."""
    recommended = list(range(1, 21))
    # Relevant items at positions 2, 5, 12, 18 (4 total test positives)
    test_positives = {2, 5, 12, 18}

    m5 = compute_ranking_metrics(recommended, test_positives, k=5)
    m10 = compute_ranking_metrics(recommended, test_positives, k=10)
    m20 = compute_ranking_metrics(recommended, test_positives, k=20)

    # K=5: hits at 2, 5 (2 hits)
    assert m5.hits == 2
    assert math.isclose(m5.precision, 2 / 5, abs_tol=1e-12)
    assert math.isclose(m5.recall, 2 / 4, abs_tol=1e-12)
    assert m5.hit_rate == 1.0
    dcg5 = 1.0 / math.log2(3) + 1.0 / math.log2(6)
    idcg5 = sum(1.0 / math.log2(p + 1) for p in range(1, 5))  # min(5, 4) = 4
    assert math.isclose(m5.ndcg, dcg5 / idcg5, abs_tol=1e-12)

    # K=10: still 2 hits (2, 5)
    assert m10.hits == 2
    assert math.isclose(m10.precision, 2 / 10, abs_tol=1e-12)
    assert math.isclose(m10.recall, 2 / 4, abs_tol=1e-12)
    assert m10.hit_rate == 1.0

    # K=20: 4 hits (2, 5, 12, 18)
    assert m20.hits == 4
    assert math.isclose(m20.precision, 4 / 20, abs_tol=1e-12)
    assert math.isclose(m20.recall, 1.0, abs_tol=1e-12)
    assert m20.hit_rate == 1.0

    # Monotonicity of Recall & Hit Rate
    assert m5.recall <= m10.recall <= m20.recall
    assert m5.hit_rate <= m10.hit_rate <= m20.hit_rate


def test_phase02_runner_invariants_cold_start_outputs_and_reproducibility(tmp_path: Path) -> None:
    """Verify full Phase 02 pipeline on synthetic data: anti-leakage, cold-start, 36/180 coverage, outputs, determinism."""
    ds = _build_synthetic_dataset()

    res1 = run_phase02_experiment(
        dataset=ds,
        lambda_reg=10.0,
        item_knn_neighbors=5,
        n_folds=5,
        seed=42,
        k_values=(5, 10, 20),
        baseline_summary_path=None,
    )
    res2 = run_phase02_experiment(
        dataset=ds,
        lambda_reg=10.0,
        item_knn_neighbors=5,
        n_folds=5,
        seed=42,
        k_values=(5, 10, 20),
        baseline_summary_path=None,
    )

    # Deterministic reproducibility: identical fold hash & identical metrics
    assert res1["fold_assignment_hash"]["combined_sha256"] == res2["fold_assignment_hash"]["combined_sha256"]
    assert res1["metrics_summary"] == res2["metrics_summary"]
    assert res1["metrics_per_fold"] == res2["metrics_per_fold"]

    # Coverage: 36 aggregate combinations (9 rows x 4 metrics) & 180 fold values (45 rows x 4 metrics)
    val = res1["experiment_validation"]
    assert val["coverage"]["actual_aggregate_combinations"] == 36
    assert val["coverage"]["actual_individual_fold_metric_values"] == 180
    assert val["invariants"]["exact_fold_partition_and_disjoint_train_test"] is True
    assert val["invariants"]["no_test_items_in_seen_train"] is True
    assert val["invariants"]["identical_candidate_mask_all_algorithms"] is True
    assert val["invariants"]["identical_eligible_users_all_algorithms_and_k"] is True

    # User 9 has exactly 1 positive rating total -> triggers cold-start fallback in the 1 fold where that positive is in test
    assert val["population_and_fallback"]["cold_start_fallback_counts"]["ease"] == 1
    assert val["population_and_fallback"]["cold_start_fallback_counts"]["item_knn"] == 1

    # Export all 8 JSON/CSV files + 5 PNG charts
    exported = export_phase02_outputs(res1, output_dir=tmp_path)
    expected_files = (
        "experiment_config.json",
        "fold_assignment_hash.json",
        "metrics_per_fold.csv",
        "metrics_summary.csv",
        "metrics_per_user.csv",
        "baseline_regression.json",
        "runtime_summary.json",
        "experiment_validation.json",
        "precision_comparison.png",
        "recall_comparison.png",
        "ndcg_comparison.png",
        "hit_rate_comparison.png",
        "algorithm_comparison_top10.png",
    )
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty output: {fname}"
    assert len(exported) == len(expected_files)

    # Verify CSV row counts match expected coverage
    with (tmp_path / "metrics_summary.csv").open("r", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    with (tmp_path / "metrics_per_fold.csv").open("r", encoding="utf-8") as f:
        fold_rows = list(csv.DictReader(f))
    assert len(summary_rows) == 9
    assert len(fold_rows) == 45


def test_phase02_historical_baseline_regression_on_movielens() -> None:
    """Verify EASE@10 and MostPopular@10 match saved hasil/ringkasan.json and 4dp PDF references."""
    if not (DEFAULT_RAW_DATA_DIR / "u.data").exists():
        pytest.skip("MovieLens 100K raw dataset not available in workspace.")
    baseline_path = DEFAULT_RESULTS_DIR / "ringkasan.json"
    if not baseline_path.exists():
        pytest.skip("Saved baseline hasil/ringkasan.json not available.")

    # If Phase 02 outputs are already generated, verify them directly; otherwise run fast check on dataset
    phase02_reg_path = DEFAULT_RESULTS_DIR / "eksperimen" / "phase02" / "baseline_regression.json"
    if phase02_reg_path.exists():
        reg = json.loads(phase02_reg_path.read_text(encoding="utf-8"))
    else:
        ds = load_movielens_100k(DEFAULT_RAW_DATA_DIR)
        res = run_phase02_experiment(
            dataset=ds,
            baseline_summary_path=baseline_path,
        )
        reg = res["baseline_regression"]

    assert reg["status"] == "PASS"
    assert reg["all_match_4dp"] is True
    assert reg["all_match_saved_full_precision"] is True

    ease_cmp = reg["comparisons"]["ease"]
    assert ease_cmp["precision_at_10"]["actual_mean_4dp"] == 0.2572
    assert ease_cmp["recall_at_10"]["actual_mean_4dp"] == 0.2840
    assert ease_cmp["ndcg_at_10"]["actual_mean_4dp"] == 0.3644
    assert ease_cmp["hit_rate_at_10"]["actual_mean_4dp"] == 0.8627

    pop_cmp = reg["comparisons"]["most_popular"]
    assert pop_cmp["precision_at_10"]["actual_mean_4dp"] == 0.1344
    assert pop_cmp["recall_at_10"]["actual_mean_4dp"] == 0.1253
    assert pop_cmp["ndcg_at_10"]["actual_mean_4dp"] == 0.1759
    assert pop_cmp["hit_rate_at_10"]["actual_mean_4dp"] == 0.6288
