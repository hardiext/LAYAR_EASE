"""Fresh 5-fold Nested CV (5 outer x 3 inner) verification for Phase 05B.

Computes all 5 outer folds freshly from raw MovieLens 100K without reusing cached weights,
records actual fit counts, compares against Phase 03 stored results, and writes:
- docs/phase05b/CV_05B.csv
- docs/phase05b/evidence/nested_cv_05b_summary.json
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.data import load_movielens_100k
from ml.evaluate import create_stratified_user_folds
from ml.experiments import compute_fold_assignment_hash

REPO = Path(r"C:\VS Code\LAYAR_EASE")
OUT_DIR = REPO / "docs" / "phase05b"
EV_DIR = OUT_DIR / "evidence"


def calc_metrics(ranked: list[int], relevant: set[int], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = sum(1 for x in top if x in relevant)
    prec = hits / k
    rec = hits / len(relevant)
    hr = 1.0 if hits > 0 else 0.0
    dcg = sum(1.0 / math.log2(idx + 2) for idx, x in enumerate(top) if x in relevant)
    ideal_k = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_k))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0
    return {"precision": prec, "recall": rec, "ndcg": ndcg, "hit_rate": hr}


def fit_ease_fresh(X: np.ndarray, lam: float) -> np.ndarray:
    G = X.T @ X
    m = G.shape[0]
    eye = np.eye(m, dtype=np.float64)
    P = np.linalg.solve(G + lam * eye, eye)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def compute_cosine_sim(X: np.ndarray) -> np.ndarray:
    C = X.T @ X
    norms = np.sqrt(np.diag(C))
    denom = norms[:, None] * norms[None, :]
    S = np.zeros_like(C, dtype=np.float64)
    np.divide(C, denom, out=S, where=denom > 0.0)
    np.fill_diagonal(S, 0.0)
    return S


def top_n_weights(S: np.ndarray, n_neighbors: int, item_ids: np.ndarray) -> np.ndarray:
    m = S.shape[0]
    W = np.zeros((m, m), dtype=np.float64)
    for j in range(m):
        col = S[:, j]
        pos = np.flatnonzero(col > 0.0)
        if pos.size == 0:
            continue
        order = np.lexsort((item_ids[pos], -col[pos]))
        chosen = pos[order[:n_neighbors]]
        W[chosen, j] = col[chosen]
    return W


def rank_top_k(scores: np.ndarray, seen_row: np.ndarray, item_ids: np.ndarray, k: int) -> list[int]:
    cand = np.flatnonzero(~seen_row)
    order = np.lexsort((item_ids[cand], -scores[cand]))
    return [int(item_ids[idx]) for idx in cand[order[:k]]]


def eval_scores_matrix(
    X_tr: np.ndarray,
    seen_tr: np.ndarray,
    W: np.ndarray | None,
    pop: np.ndarray,
    eligible_users: list[int],
    u_to_idx: dict[int, int],
    item_ids: np.ndarray,
    test_pos: dict[int, set[int]],
    ks: tuple[int, ...],
) -> dict[int, dict[str, float]]:
    max_k = max(ks)
    acc = {k: defaultdict(list) for k in ks}
    for u in eligible_users:
        ui = u_to_idx[u]
        if W is not None and X_tr[ui].sum() > 0.0:
            sc = X_tr[ui] @ W
        else:
            sc = pop
        top_max = rank_top_k(sc, seen_tr[ui], item_ids, max_k)
        rel = test_pos[u]
        for k in ks:
            mvals = calc_metrics(top_max[:k], rel, k)
            for mk, mv in mvals.items():
                acc[k][mk].append(mv)
    return {k: {mk: float(np.mean(acc[k][mk])) for mk in ("precision", "recall", "ndcg", "hit_rate")} for k in ks}


def build_matrices(rows, n_users: int, n_items: int, u_to_idx: dict[int, int], i_to_idx: dict[int, int]):
    X = np.zeros((n_users, n_items), dtype=np.float64)
    seen = np.zeros((n_users, n_items), dtype=bool)
    for r in rows:
        ui, ii = u_to_idx[r.user_id], i_to_idx[r.movie_id]
        seen[ui, ii] = True
        if r.rating >= 4:
            X[ui, ii] = 1.0
    return X, seen


def main() -> None:
    t0 = time.perf_counter()
    ds = load_movielens_100k(REPO / "data" / "raw" / "ml-100k")
    outer_folds = create_stratified_user_folds(ds.ratings, n_folds=5, seed=42)
    fhash = compute_fold_assignment_hash(outer_folds)
    assert fhash["combined_sha256"] == "b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b"

    n_users, n_items = len(ds.user_ids), len(ds.item_ids)
    u_to_idx, i_to_idx = ds.user_id_to_idx, ds.item_id_to_idx
    item_ids = ds.item_ids

    ease_grid = [10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
    knn_grid = [10, 20, 40, 60, 80, 100]

    # Load prior Phase 03 outer results for parity check
    prior_outer = {}
    with (REPO / "hasil" / "eksperimen" / "phase03" / "outer_metrics_per_fold.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prior_outer[(r["configuration"], int(r["fold"]), int(r["k"]))] = {
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "ndcg": float(r["ndcg"]),
                "hit_rate": float(r["hit_rate"]),
            }

    cv_rows: list[dict] = []
    fit_counts = {"ease_inner": 0, "knn_inner": 0, "ease_outer": 0, "knn_outer": 0, "most_popular_outer": 0}
    selected_per_fold = []
    max_abs_diff_vs_p3 = 0.0

    for f_idx in range(5):
        fold_num = f_idx + 1
        outer_train = [r for i, fld in enumerate(outer_folds) if i != f_idx for r in fld]
        outer_test = outer_folds[f_idx]

        # Disjoint check
        assert not ({(r.user_id, r.movie_id) for r in outer_train} & {(r.user_id, r.movie_id) for r in outer_test})

        # Inner 3-fold CV on outer_train ONLY (seed = 42 + fold_num)
        inner_folds = create_stratified_user_folds(outer_train, n_folds=3, seed=42 + fold_num)
        ease_in_scores = {lam: [] for lam in ease_grid}
        knn_in_scores = {nb: [] for nb in knn_grid}

        for inf in range(3):
            itr = [r for i, fld in enumerate(inner_folds) if i != inf for r in fld]
            iva = inner_folds[inf]
            X_in, seen_in = build_matrices(itr, n_users, n_items, u_to_idx, i_to_idx)
            pop_in = X_in.sum(axis=0)
            val_pos: dict[int, set[int]] = defaultdict(set)
            for r in iva:
                if r.rating >= 4:
                    val_pos[r.user_id].add(r.movie_id)
            elig_in = [int(u) for u in ds.user_ids if len(val_pos[int(u)]) > 0]

            # EASE inner candidates
            for lam in ease_grid:
                B_in = fit_ease_fresh(X_in, lam)
                fit_counts["ease_inner"] += 1
                res = eval_scores_matrix(X_in, seen_in, B_in, pop_in, elig_in, u_to_idx, item_ids, val_pos, (10,))
                ease_in_scores[lam].append(res[10]["ndcg"])

            # Item-KNN inner candidates (reuse cosine S within same inner training fold!)
            S_in = compute_cosine_sim(X_in)
            for nb in knn_grid:
                W_in = top_n_weights(S_in, nb, item_ids)
                fit_counts["knn_inner"] += 1
                res = eval_scores_matrix(X_in, seen_in, W_in, pop_in, elig_in, u_to_idx, item_ids, val_pos, (10,))
                knn_in_scores[nb].append(res[10]["ndcg"])

        ease_means = {lam: float(np.mean(v)) for lam, v in ease_in_scores.items()}
        knn_means = {nb: float(np.mean(v)) for nb, v in knn_in_scores.items()}
        best_lam = min(lam for lam, v in ease_means.items() if v >= max(ease_means.values()) - 1e-12)
        best_nb = min(nb for nb, v in knn_means.items() if v >= max(knn_means.values()) - 1e-12)
        selected_per_fold.append({"fold": fold_num, "ease_lambda": best_lam, "itemknn_n": best_nb})

        # Outer evaluation on untouched outer_test
        X_out, seen_out = build_matrices(outer_train, n_users, n_items, u_to_idx, i_to_idx)
        pop_out = X_out.sum(axis=0)
        test_pos: dict[int, set[int]] = defaultdict(set)
        for r in outer_test:
            if r.rating >= 4:
                test_pos[r.user_id].add(r.movie_id)
        elig_out = [int(u) for u in ds.user_ids if len(test_pos[int(u)]) > 0]

        S_out = compute_cosine_sim(X_out)
        configs = [
            ("most_popular", "pop_only", None),
            ("item_knn_fixed", "N=40", top_n_weights(S_out, 40, item_ids)),
            ("item_knn_tuned", f"N={best_nb}", top_n_weights(S_out, best_nb, item_ids)),
            ("ease_fixed", "lambda=100", fit_ease_fresh(X_out, 100.0)),
            ("ease_tuned", f"lambda={int(best_lam)}", fit_ease_fresh(X_out, best_lam)),
        ]
        fit_counts["most_popular_outer"] += 1
        fit_counts["knn_outer"] += 2
        fit_counts["ease_outer"] += 2

        for cfg_name, param_str, W_mat in configs:
            res = eval_scores_matrix(X_out, seen_out, W_mat, pop_out, elig_out, u_to_idx, item_ids, test_pos, (5, 10, 20))
            for k in (5, 10, 20):
                for mname in ("precision", "recall", "ndcg", "hit_rate"):
                    val = res[k][mname]
                    prior_val = prior_outer[(cfg_name, fold_num, k)][mname]
                    diff = abs(val - prior_val)
                    max_abs_diff_vs_p3 = max(max_abs_diff_vs_p3, diff)
                    cv_rows.append({
                        "protocol": "nested_5x3_outer_fresh",
                        "fold": str(fold_num),
                        "model": cfg_name,
                        "parameters": param_str,
                        "K": str(k),
                        "metric": mname,
                        "value": f"{val:.12f}",
                        "origin": "newly_computed",
                        "status": "PASS" if diff <= 1e-8 else "FAIL",
                    })
        print(f"Outer Fold {fold_num}/5 done: best_lam={best_lam}, best_nb={best_nb}, max_diff={max_abs_diff_vs_p3:.2e}", flush=True)

    # Also append final 5-fold selection (seed=142) summary rows from Phase 04 artifact (clearly marked loaded_from_prior_artifact)
    p4 = json.loads((REPO / "hasil" / "eksperimen" / "phase04" / "final_model_selection.json").read_text(encoding="utf-8"))
    for vr in p4["validation_results"]:
        cv_rows.append({
            "protocol": "final_5fold_selection_seed142",
            "fold": "ALL_5_MEAN",
            "model": "ease_dev_selection",
            "parameters": f"lambda={int(vr['lambda_reg'])}",
            "K": "10",
            "metric": "ndcg",
            "value": f"{vr['ndcg_at_10_mean']:.12f}",
            "origin": "loaded_from_prior_artifact",
            "status": "PASS",
        })

    # Write CV_05B.csv
    with (OUT_DIR / "CV_05B.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["protocol", "fold", "model", "parameters", "K", "metric", "value", "origin", "status"])
        w.writeheader()
        w.writerows(cv_rows)

    elapsed = time.perf_counter() - t0
    summary = {
        "status": "PASS" if max_abs_diff_vs_p3 <= 1e-8 else "FAIL",
        "elapsed_seconds": round(elapsed, 2),
        "outer_fold_sha256": fhash["combined_sha256"],
        "fit_counts": fit_counts,
        "total_fits": sum(fit_counts.values()),
        "selected_per_fold": selected_per_fold,
        "max_abs_diff_vs_phase03": max_abs_diff_vs_p3,
        "cv_csv_rows": len(cv_rows),
        "cv_csv_failures": sum(1 for r in cv_rows if r["status"] != "PASS"),
    }
    (EV_DIR / "nested_cv_05b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
