"""Isolated final demonstration model selection via internal CV on full cleaned development data.

Preserves historical baseline artifacts (ml/artifacts/, lambda=100) untouched.
Trains and exports the selected final demonstration model separately to ml/artifacts/final/
(gitignored) and records the selection audit report in hasil/eksperimen/phase04/final_model_selection.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.artifacts import load_artifacts, save_artifacts
from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    EVAL_SEED,
    NUM_FOLDS,
    POSITIVE_THRESHOLD,
)
from ml.data import CleanDataset, build_interaction_matrices, load_movielens_100k
from ml.evaluate import create_stratified_user_folds
from ml.experiments import PHASE02_METRICS, compute_fold_assignment_hash
from ml.model import fit_ease, fit_most_popular
from ml.tuning import (
    EASE_LAMBDA_CANDIDATES,
    SELECTION_TIE_TOLERANCE,
    _evaluate_model_on_users,
    fit_ease_from_gram,
    select_best_candidate,
)

DEFAULT_FINAL_ARTIFACTS_DIR = DEFAULT_ARTIFACTS_DIR / "final"
DEFAULT_PHASE04_DIR = DEFAULT_RESULTS_DIR / "eksperimen" / "phase04"
FINAL_SELECTION_SEED = EVAL_SEED + 100  # 142: distinct deterministic seed for deployment CV


def select_and_train_final_model(
    dataset: CleanDataset,
    final_artifacts_dir: Path = DEFAULT_FINAL_ARTIFACTS_DIR,
    output_dir: Path = DEFAULT_PHASE04_DIR,
    candidate_lambdas: tuple[float, ...] = EASE_LAMBDA_CANDIDATES,
    n_folds: int = NUM_FOLDS,
    seed: int = FINAL_SELECTION_SEED,
    positive_threshold: int = POSITIVE_THRESHOLD,
    tie_tolerance: float = SELECTION_TIE_TOLERANCE,
) -> dict:
    """Select final deployment lambda via deterministic internal CV and train full-data demo model."""
    t_start = time.perf_counter()

    folds = create_stratified_user_folds(
        dataset.ratings,
        n_folds=n_folds,
        seed=seed,
        positive_threshold=positive_threshold,
    )
    fold_hash = compute_fold_assignment_hash(folds)
    all_user_ids = dataset.user_ids.tolist()

    per_candidate_folds: dict[float, list[dict[str, float]]] = {
        float(lam): [] for lam in candidate_lambdas
    }

    for fold_idx in range(n_folds):
        val_ratings = folds[fold_idx]
        train_ratings = [r for idx, f in enumerate(folds) if idx != fold_idx for r in f]

        X_tr, seen_tr = build_interaction_matrices(
            train_ratings,
            user_id_to_idx=dataset.user_id_to_idx,
            item_id_to_idx=dataset.item_id_to_idx,
            positive_threshold=positive_threshold,
        )
        pop_tr = fit_most_popular(X_tr).astype(np.float64)
        val_pos_by_user: dict[int, set[int]] = {}
        for r in val_ratings:
            if r.rating >= positive_threshold:
                val_pos_by_user.setdefault(r.user_id, set()).add(r.movie_id)
        eval_users = [uid for uid in all_user_ids if uid in val_pos_by_user]

        G_tr = X_tr.T @ X_tr
        for lam in candidate_lambdas:
            B_tr = fit_ease_from_gram(G_tr, reg=float(lam))
            means_by_k, _ = _evaluate_model_on_users(
                dataset=dataset,
                X_train=X_tr,
                seen_train=seen_tr,
                pop_scores=pop_tr,
                weight_matrix=B_tr,
                scorer_kind="ease",
                test_pos_by_user=val_pos_by_user,
                evaluated_user_ids=eval_users,
                k_values=(10,),
            )
            per_candidate_folds[float(lam)].append(means_by_k[10])

    validation_results: list[dict] = []
    ndcg_means: dict[float, float] = {}
    for lam in candidate_lambdas:
        lam_f = float(lam)
        rows = per_candidate_folds[lam_f]
        entry: dict = {"lambda_reg": lam_f, "n_folds": n_folds}
        for m in PHASE02_METRICS:
            vals = np.array([r[m] for r in rows], dtype=np.float64)
            entry[f"{m}_at_10_mean"] = float(np.mean(vals))
            entry[f"{m}_at_10_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ndcg_means[lam_f] = entry["ndcg_at_10_mean"]
        validation_results.append(entry)

    selected_lambda, best_val_ndcg = select_best_candidate(
        ndcg_means, tie_tolerance=tie_tolerance
    )
    selected_lambda_f = float(selected_lambda)

    # Train final demonstration model on 100% cleaned dataset with selected lambda
    B_final = fit_ease(dataset.X, reg=selected_lambda_f)
    popularity_final = fit_most_popular(dataset.X)
    manifest_path = save_artifacts(
        dataset=dataset,
        B=B_final,
        popularity=popularity_final,
        artifacts_dir=final_artifacts_dir,
        lambda_reg=selected_lambda_f,
    )
    loaded = load_artifacts(final_artifacts_dir)

    model_id = f"layar-ease-final-lambda{int(selected_lambda_f)}"
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_identifier": model_id,
        "selected_lambda": selected_lambda_f,
        "historical_baseline_lambda": 100.0,
        "positive_threshold": positive_threshold,
        "dataset_fingerprint": {
            "input_hashes": dataset.input_hashes,
            "clean_ratings": dataset.stats.clean_ratings,
            "clean_users": dataset.stats.clean_users,
            "clean_items": dataset.stats.clean_items,
            "positive_ratings": dataset.stats.positive_ratings,
        },
        "training_interaction_count": dataset.stats.clean_ratings,
        "selection_protocol": {
            "method": f"{n_folds}-fold internal cross-validation on complete cleaned development dataset",
            "seed": seed,
            "fold_assignment_sha256": fold_hash["combined_sha256"],
            "selection_metric": "ndcg@10",
            "tie_tolerance": tie_tolerance,
            "tie_rule": "smaller lambda",
            "candidate_values": [float(c) for c in candidate_lambdas],
            "note": (
                "Skor validasi di bawah ini adalah estimasi seleksi internal untuk memilih λ deployment, "
                "bukan skor uji langsung dari model akhir yang dilatih pada 100% data bersih."
            ),
        },
        "best_validation_ndcg_at_10": float(best_val_ndcg),
        "validation_results": validation_results,
        "artifacts": {
            "directory": str(final_artifacts_dir),
            "manifest_path": str(manifest_path),
            "artifact_hashes": loaded.manifest["artifact_hashes"],
            "id_order_hashes": loaded.manifest["id_order_hashes"],
            "gitignored": True,
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 4),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / "final_model_selection.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pilih λ akhir via internal CV dan latih model demonstrasi akhir secara terpisah."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--final-artifacts-dir", type=Path, default=DEFAULT_FINAL_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE04_DIR)
    args = parser.parse_args()

    dataset = load_movielens_100k(args.raw_dir)
    report = select_and_train_final_model(
        dataset=dataset,
        final_artifacts_dir=args.final_artifacts_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
