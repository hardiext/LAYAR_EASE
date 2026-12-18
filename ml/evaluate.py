"""Auditable 5-fold cross-validation evaluator for EASE vs MostPopular on MovieLens 100K."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from dataclasses import asdict, dataclass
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
    EVAL_TOP_K,
    LAMBDA_REG,
    NUM_FOLDS,
    PDF_REFERENCE_FOLD_COUNTS,
    PDF_REFERENCE_METRICS,
    POSITIVE_THRESHOLD,
)
from ml.data import CleanDataset, RatingRecord, build_interaction_matrices, load_movielens_100k
from ml.model import fit_ease, fit_most_popular, rank_candidates, score_ease_user


@dataclass(frozen=True)
class UserMetrics:
    """Single evaluated user's Top-K ranking metrics."""

    hits: int
    test_positives: int
    precision: float
    recall: float
    ndcg: float
    hit_rate: float


def compute_ranking_metrics(
    recommended_ids: list[int],
    test_positive_ids: set[int],
    k: int = EVAL_TOP_K,
) -> UserMetrics:
    """Compute Precision@K, Recall@K, nDCG@K, and Hit Rate@K for a single user.

    Raises ValueError if test_positive_ids is empty (users without test positives must be excluded).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    num_pos = len(test_positive_ids)
    if num_pos == 0:
        raise ValueError("Cannot compute metrics for a user with zero test positives.")

    top_k_recs = recommended_ids[:k]
    hits = 0
    dcg = 0.0
    for pos, mid in enumerate(top_k_recs, start=1):
        if mid in test_positive_ids:
            hits += 1
            dcg += 1.0 / math.log2(pos + 1)

    ideal_hits = min(k, num_pos)
    idcg = sum(1.0 / math.log2(pos + 1) for pos in range(1, ideal_hits + 1))

    return UserMetrics(
        hits=hits,
        test_positives=num_pos,
        precision=hits / float(k),
        recall=hits / float(num_pos),
        ndcg=dcg / idcg if idcg > 0.0 else 0.0,
        hit_rate=1.0 if hits > 0 else 0.0,
    )


def create_stratified_user_folds(
    ratings: list[RatingRecord],
    n_folds: int = NUM_FOLDS,
    seed: int = EVAL_SEED,
    positive_threshold: int = POSITIVE_THRESHOLD,
) -> list[list[RatingRecord]]:
    """Create deterministic 5-fold split stratified by positive (4-5) vs non-positive (1-3) per user.

    Algorithm:
    - Group clean ratings by user_id in ascending user_id order.
    - Within each user, sort positives (rating >= 4) and non-positives (rating < 4) by movie_id ascending.
    - Shuffle each group independently using numpy.random.default_rng(seed).
    - Assign ratings round-robin across folds using a continuing global offset to keep fold sizes balanced.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")

    by_user: dict[int, list[RatingRecord]] = {}
    for rec in ratings:
        by_user.setdefault(rec.user_id, []).append(rec)

    rng = np.random.default_rng(seed)
    folds: list[list[RatingRecord]] = [[] for _ in range(n_folds)]
    offset = 0

    for uid in sorted(by_user.keys()):
        user_recs = sorted(by_user[uid], key=lambda r: r.movie_id)
        positives = [r for r in user_recs if r.rating >= positive_threshold]
        non_positives = [r for r in user_recs if r.rating < positive_threshold]

        if len(positives) > 1:
            perm_pos = rng.permutation(len(positives))
            positives = [positives[int(i)] for i in perm_pos]
        if len(non_positives) > 1:
            perm_neg = rng.permutation(len(non_positives))
            non_positives = [non_positives[int(i)] for i in perm_neg]

        for rec in positives:
            folds[offset % n_folds].append(rec)
            offset += 1
        for rec in non_positives:
            folds[offset % n_folds].append(rec)
            offset += 1

    # Audit assertions: exact partition of clean ratings with zero overlap
    all_assigned: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for f_recs in folds:
        for r in f_recs:
            pair = (r.user_id, r.movie_id)
            assert pair not in seen_pairs, f"Duplicate (user, movie) pair across folds: {pair}"
            seen_pairs.add(pair)
            all_assigned.append(pair)

    expected_pairs = {(r.user_id, r.movie_id) for r in ratings}
    assert len(all_assigned) == len(ratings), (
        f"Assigned count {len(all_assigned)} != clean ratings count {len(ratings)}"
    )
    assert seen_pairs == expected_pairs, "Union of fold test sets does not match clean ratings exactly."

    return folds


def history_bucket_label(train_positive_count: int) -> str:
    """Bucket label for user's positive training history length."""
    if train_positive_count <= 19:
        return "0-19"
    if train_positive_count <= 49:
        return "20-49"
    return "50+"


def evaluate_5fold(
    dataset: CleanDataset,
    lambda_reg: float = LAMBDA_REG,
    n_folds: int = NUM_FOLDS,
    seed: int = EVAL_SEED,
    k: int = EVAL_TOP_K,
) -> dict:
    """Run full 5-fold cross-validation comparing EASE and MostPopular with strict anti-leakage checks."""
    folds = create_stratified_user_folds(
        dataset.ratings,
        n_folds=n_folds,
        seed=seed,
        positive_threshold=POSITIVE_THRESHOLD,
    )

    per_fold_rows: list[dict] = []
    per_user_rows: list[dict] = []

    fold_ease_metrics: list[dict[str, float]] = []
    fold_pop_metrics: list[dict[str, float]] = []
    ease_fallback_in_eval_pairs = 0

    all_user_ids = dataset.user_ids.tolist()
    total_users = len(all_user_ids)

    for fold_idx in range(n_folds):
        fold_num = fold_idx + 1
        test_ratings = folds[fold_idx]
        train_ratings = [
            rec for idx, f in enumerate(folds) if idx != fold_idx for rec in f
        ]

        # Anti-leakage assertion 1: train and test are strictly disjoint
        train_pairs = {(r.user_id, r.movie_id) for r in train_ratings}
        test_pairs = {(r.user_id, r.movie_id) for r in test_ratings}
        assert train_pairs.isdisjoint(test_pairs), f"Fold {fold_num}: train and test overlap!"
        assert len(train_pairs) + len(test_pairs) == len(dataset.ratings), (
            f"Fold {fold_num}: train + test != total clean ratings!"
        )

        # Build X, Seen, B, popularity strictly from train_ratings of this fold
        X_train, seen_train = build_interaction_matrices(
            train_ratings,
            user_id_to_idx=dataset.user_id_to_idx,
            item_id_to_idx=dataset.item_id_to_idx,
            positive_threshold=POSITIVE_THRESHOLD,
        )
        B_fold = fit_ease(X_train, reg=lambda_reg)
        pop_fold = fit_most_popular(X_train)
        pop_scores = pop_fold.astype(np.float64)

        assert np.all(np.diag(B_fold) == 0.0), f"Fold {fold_num}: diag(B) is not zero!"

        # Group test positives per user
        test_pos_by_user: dict[int, set[int]] = {}
        test_all_by_user: dict[int, set[int]] = {}
        for r in test_ratings:
            test_all_by_user.setdefault(r.user_id, set()).add(r.movie_id)
            if r.rating >= POSITIVE_THRESHOLD:
                test_pos_by_user.setdefault(r.user_id, set()).add(r.movie_id)

        # Anti-leakage assertion 2: held-out test items MUST NOT be marked as seen in seen_train
        for uid, test_mids in test_all_by_user.items():
            u_idx = dataset.user_id_to_idx[uid]
            for mid in test_mids:
                i_idx = dataset.item_id_to_idx[mid]
                assert not seen_train[u_idx, i_idx], (
                    f"Fold {fold_num}: test item ({uid}, {mid}) leaked into seen_train!"
                )

        ease_p, ease_r, ease_n, ease_h = [], [], [], []
        pop_p, pop_r, pop_n, pop_h = [], [], [], []
        evaluated_users = 0
        excluded_users = 0

        for uid in all_user_ids:
            test_pos = test_pos_by_user.get(uid)
            if not test_pos:
                excluded_users += 1
                continue

            evaluated_users += 1
            u_idx = dataset.user_id_to_idx[uid]
            user_seen_train = seen_train[u_idx]
            user_x_train = X_train[u_idx]
            train_pos_count = int(np.sum(user_x_train > 0.0))

            # Identical candidate mask (~user_seen_train) for BOTH EASE and MostPopular
            ease_mask = user_seen_train
            pop_mask = user_seen_train
            assert np.array_equal(ease_mask, pop_mask)

            if train_pos_count > 0:
                ease_scores = score_ease_user(user_x_train, B_fold)
                ease_used_fallback = False
            else:
                ease_scores = pop_scores
                ease_used_fallback = True
                ease_fallback_in_eval_pairs += 1

            ease_ranked_idx = rank_candidates(ease_scores, ease_mask, dataset.item_ids, top_k=k)
            pop_ranked_idx = rank_candidates(pop_scores, pop_mask, dataset.item_ids, top_k=k)

            ease_rec_ids = [int(dataset.item_ids[i]) for i in ease_ranked_idx]
            pop_rec_ids = [int(dataset.item_ids[i]) for i in pop_ranked_idx]

            m_ease = compute_ranking_metrics(ease_rec_ids, test_pos, k=k)
            m_pop = compute_ranking_metrics(pop_rec_ids, test_pos, k=k)

            ease_p.append(m_ease.precision)
            ease_r.append(m_ease.recall)
            ease_n.append(m_ease.ndcg)
            ease_h.append(m_ease.hit_rate)

            pop_p.append(m_pop.precision)
            pop_r.append(m_pop.recall)
            pop_n.append(m_pop.ndcg)
            pop_h.append(m_pop.hit_rate)

            per_user_rows.append(
                {
                    "fold": fold_num,
                    "user_id": uid,
                    "train_positives": train_pos_count,
                    "history_bucket": history_bucket_label(train_pos_count),
                    "test_positives": len(test_pos),
                    "ease_used_fallback": ease_used_fallback,
                    "ease_hits": m_ease.hits,
                    "ease_precision_at_10": m_ease.precision,
                    "ease_recall_at_10": m_ease.recall,
                    "ease_ndcg_at_10": m_ease.ndcg,
                    "ease_hit_rate_at_10": m_ease.hit_rate,
                    "most_popular_hits": m_pop.hits,
                    "most_popular_precision_at_10": m_pop.precision,
                    "most_popular_recall_at_10": m_pop.recall,
                    "most_popular_ndcg_at_10": m_pop.ndcg,
                    "most_popular_hit_rate_at_10": m_pop.hit_rate,
                }
            )

        assert evaluated_users + excluded_users == total_users

        test_positives_total = sum(1 for r in test_ratings if r.rating >= POSITIVE_THRESHOLD)
        ease_fold_summary = {
            "precision_at_10": float(np.mean(ease_p)),
            "recall_at_10": float(np.mean(ease_r)),
            "ndcg_at_10": float(np.mean(ease_n)),
            "hit_rate_at_10": float(np.mean(ease_h)),
        }
        pop_fold_summary = {
            "precision_at_10": float(np.mean(pop_p)),
            "recall_at_10": float(np.mean(pop_r)),
            "ndcg_at_10": float(np.mean(pop_n)),
            "hit_rate_at_10": float(np.mean(pop_h)),
        }
        fold_ease_metrics.append(ease_fold_summary)
        fold_pop_metrics.append(pop_fold_summary)

        per_fold_rows.append(
            {
                "fold": fold_num,
                "train_ratings": len(train_ratings),
                "test_ratings": len(test_ratings),
                "test_positives": test_positives_total,
                "evaluated_users": evaluated_users,
                "excluded_users": excluded_users,
                "ease_precision_at_10": ease_fold_summary["precision_at_10"],
                "ease_recall_at_10": ease_fold_summary["recall_at_10"],
                "ease_ndcg_at_10": ease_fold_summary["ndcg_at_10"],
                "ease_hit_rate_at_10": ease_fold_summary["hit_rate_at_10"],
                "most_popular_precision_at_10": pop_fold_summary["precision_at_10"],
                "most_popular_recall_at_10": pop_fold_summary["recall_at_10"],
                "most_popular_ndcg_at_10": pop_fold_summary["ndcg_at_10"],
                "most_popular_hit_rate_at_10": pop_fold_summary["hit_rate_at_10"],
            }
        )

    def _agg(fold_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for metric_name in ("precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"):
            vals = np.array([f[metric_name] for f in fold_list], dtype=np.float64)
            out[metric_name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        return out

    ease_agg = _agg(fold_ease_metrics)
    pop_agg = _agg(fold_pop_metrics)

    # History-length bucket analysis (equal weight per evaluated user-fold pair)
    buckets_order = ("0-19", "20-49", "50+")
    history_buckets: list[dict] = []
    for bucket_name in buckets_order:
        rows = [r for r in per_user_rows if r["history_bucket"] == bucket_name]
        history_buckets.append(
            {
                "bucket": bucket_name,
                "label": "50 atau lebih" if bucket_name == "50+" else bucket_name,
                "pairs": len(rows),
                "ease_precision_at_10": float(np.mean([r["ease_precision_at_10"] for r in rows])) if rows else 0.0,
                "ease_recall_at_10": float(np.mean([r["ease_recall_at_10"] for r in rows])) if rows else 0.0,
                "ease_ndcg_at_10": float(np.mean([r["ease_ndcg_at_10"] for r in rows])) if rows else 0.0,
                "ease_hit_rate_at_10": float(np.mean([r["ease_hit_rate_at_10"] for r in rows])) if rows else 0.0,
                "most_popular_precision_at_10": float(np.mean([r["most_popular_precision_at_10"] for r in rows])) if rows else 0.0,
                "most_popular_recall_at_10": float(np.mean([r["most_popular_recall_at_10"] for r in rows])) if rows else 0.0,
                "most_popular_ndcg_at_10": float(np.mean([r["most_popular_ndcg_at_10"] for r in rows])) if rows else 0.0,
                "most_popular_hit_rate_at_10": float(np.mean([r["most_popular_hit_rate_at_10"] for r in rows])) if rows else 0.0,
            }
        )

    # Diagnostic comparison against PDF report figures (strictly post-hoc!)
    pdf_fold_comparison = []
    fold_counts_exact_match = True
    for row, ref in zip(per_fold_rows, PDF_REFERENCE_FOLD_COUNTS):
        diff_test = row["test_ratings"] - ref["test_ratings"]
        diff_pos = row["test_positives"] - ref["test_positives"]
        diff_users = row["evaluated_users"] - ref["evaluated_users"]
        if diff_test != 0 or diff_pos != 0 or diff_users != 0:
            fold_counts_exact_match = False
        pdf_fold_comparison.append(
            {
                "fold": row["fold"],
                "actual_test_ratings": row["test_ratings"],
                "pdf_test_ratings": ref["test_ratings"],
                "delta_test_ratings": diff_test,
                "actual_test_positives": row["test_positives"],
                "pdf_test_positives": ref["test_positives"],
                "delta_test_positives": diff_pos,
                "actual_evaluated_users": row["evaluated_users"],
                "pdf_evaluated_users": ref["evaluated_users"],
                "delta_evaluated_users": diff_users,
            }
        )

    pdf_metric_comparison: dict[str, dict[str, dict[str, float]]] = {}
    metrics_exact_match_4dp = True
    for model_key, agg_dict in (("ease", ease_agg), ("most_popular", pop_agg)):
        pdf_metric_comparison[model_key] = {}
        for m_name in ("precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"):
            actual_val = agg_dict[m_name]["mean"]
            ref_val = PDF_REFERENCE_METRICS[model_key][m_name]
            delta = actual_val - ref_val
            if round(actual_val, 4) != round(ref_val, 4):
                metrics_exact_match_4dp = False
            pdf_metric_comparison[model_key][m_name] = {
                "actual": actual_val,
                "actual_4dp": round(actual_val, 4),
                "pdf_reference": ref_val,
                "delta": delta,
                "delta_4dp": round(delta, 4),
            }

    pdf_reproduction_status = (
        "MATCH" if (fold_counts_exact_match and metrics_exact_match_4dp) else "DIFF"
    )

    ease_beats_pop_all_folds = all(
        row["ease_precision_at_10"] > row["most_popular_precision_at_10"]
        and row["ease_recall_at_10"] > row["most_popular_recall_at_10"]
        and row["ease_ndcg_at_10"] > row["most_popular_ndcg_at_10"]
        and row["ease_hit_rate_at_10"] > row["most_popular_hit_rate_at_10"]
        for row in per_fold_rows
    )

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "completed",
        "implementation_note": (
            "Reimplementasi penuh dari spesifikasi LAYAR_MASTER_PROMPT.md "
            "(kode asli Layar_Source.zip tidak tersedia di workspace)."
        ),
        "config": {
            "lambda_reg": float(lambda_reg),
            "n_folds": n_folds,
            "seed": seed,
            "top_k": k,
            "positive_threshold": POSITIVE_THRESHOLD,
            "rng": "numpy.random.default_rng(42)",
            "split_strategy": (
                "Per user sorted by movie_id ascending; positives (4-5) and non-positives (1-3) "
                "shuffled independently via rng.permutation, assigned round-robin with continuing global offset."
            ),
            "tie_break": "score descending, canonical movie_id ascending",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "dataset": {
            "input_hashes": dataset.input_hashes,
            "cleaning_stats": asdict(dataset.stats),
        },
        "total_evaluated_user_fold_pairs": len(per_user_rows),
        "ease_fallback_in_eval_pairs": ease_fallback_in_eval_pairs,
        "ease_beats_most_popular_all_folds": ease_beats_pop_all_folds,
        "models": {
            "ease": ease_agg,
            "most_popular": pop_agg,
        },
        "deltas_ease_minus_most_popular": {
            m_name: ease_agg[m_name]["mean"] - pop_agg[m_name]["mean"]
            for m_name in ("precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10")
        },
        "folds": per_fold_rows,
        "history_buckets": history_buckets,
        "pdf_diagnostic": {
            "reproduction_status": pdf_reproduction_status,
            "fold_counts_exact_match": fold_counts_exact_match,
            "metrics_exact_match_4dp": metrics_exact_match_4dp,
            "fold_comparison": pdf_fold_comparison,
            "metric_comparison": pdf_metric_comparison,
        },
    }

    return {
        "summary": summary,
        "per_fold_rows": per_fold_rows,
        "per_user_rows": per_user_rows,
    }


def export_evaluation_outputs(eval_result: dict, results_dir: Path) -> dict[str, Path]:
    """Write CSVs, JSON summary, experiment config, and matplotlib charts to hasil/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = eval_result["summary"]
    per_fold_rows = eval_result["per_fold_rows"]
    per_user_rows = eval_result["per_user_rows"]

    per_fold_path = results_dir / "per_fold.csv"
    if per_fold_rows:
        with per_fold_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_fold_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_fold_rows)

    per_user_path = results_dir / "per_pengguna.csv"
    if per_user_rows:
        with per_user_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_user_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_user_rows)

    summary_path = results_dir / "ringkasan.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    config_path = results_dir / "konfigurasi_eksperimen.json"
    config_payload = {
        "generated_at": summary["generated_at"],
        "config": summary["config"],
        "input_hashes": summary["dataset"]["input_hashes"],
    }
    config_path.write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Chart 1: EASE vs MostPopular Top-10 comparison
    chart_metrics_path = results_dir / "perbandingan_metrik.png"
    labels = ["Precision@10", "Recall@10", "nDCG@10", "Hit Rate@10"]
    keys = ["precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"]
    ease_vals = [summary["models"]["ease"][k]["mean"] for k in keys]
    pop_vals = [summary["models"]["most_popular"][k]["mean"] for k in keys]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    fig.patch.set_facecolor("#FAF8F4")
    ax.set_facecolor("#FAF8F4")
    b1 = ax.bar(x - width / 2, ease_vals, width, label="EASE (λ=100)", color="#14594A")
    b2 = ax.bar(x + width / 2, pop_vals, width, label="MostPopular", color="#9AA8A3")
    ax.set_ylabel("Skor (0–1)")
    ax.set_title("Perbandingan Rata-Rata 5-Fold Top-10: EASE vs MostPopular", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(chart_metrics_path)
    plt.close(fig)

    # Chart 2: History length buckets
    chart_buckets_path = results_dir / "pengaruh_panjang_riwayat.png"
    buckets = summary["history_buckets"]
    b_labels = [b["label"] for b in buckets]
    b_p = [b["ease_precision_at_10"] for b in buckets]
    b_r = [b["ease_recall_at_10"] for b in buckets]
    b_hr = [b["ease_hit_rate_at_10"] for b in buckets]

    xb = np.arange(len(b_labels))
    wb = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    fig.patch.set_facecolor("#FAF8F4")
    ax.set_facecolor("#FAF8F4")
    ax.bar(xb - wb, b_p, wb, label="Precision@10", color="#14594A")
    ax.bar(xb, b_r, wb, label="Recall@10", color="#F28B63")
    ax.bar(xb + wb, b_hr, wb, label="Hit Rate@10", color="#3A6B60")
    ax.set_ylabel("Skor EASE (0–1)")
    ax.set_xlabel("Jumlah Film Positif dalam Data Latih")
    ax.set_title("Pengaruh Panjang Riwayat Positif terhadap Metrik EASE@10", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chart_buckets_path)
    plt.close(fig)

    return {
        "per_fold_csv": per_fold_path,
        "per_pengguna_csv": per_user_path,
        "ringkasan_json": summary_path,
        "konfigurasi_json": config_path,
        "chart_metrics": chart_metrics_path,
        "chart_buckets": chart_buckets_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jalankan evaluasi 5-fold cross-validation EASE vs MostPopular pada MovieLens 100K."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--lambda-reg", type=float, default=LAMBDA_REG)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    args = parser.parse_args()

    dataset = load_movielens_100k(args.raw_dir)
    result = evaluate_5fold(dataset, lambda_reg=args.lambda_reg, seed=args.seed)
    paths = export_evaluation_outputs(result, args.results_dir)
    # Read back ringkasan.json to confirm clean round-trip serialization
    reloaded = json.loads(paths["ringkasan_json"].read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "exported_files": {k: str(v) for k, v in paths.items()},
                "models": reloaded["models"],
                "history_buckets": reloaded["history_buckets"],
                "pdf_diagnostic": reloaded["pdf_diagnostic"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
