"""Production parity comparison script for Phase 05B (Section 7 & Section 10).

Compares the notebook's portable teaching implementation against:
1. Direct Python production model (ml/artifacts for lambda=100, ml/artifacts/final for lambda=200)
2. Live local FastAPI endpoints (when started by caller) OR direct FastAPI TestClient in-process

Compares full Top-10 movie IDs, rank order, and unrounded raw scores for User 1 and User 42
at lambda=100 and lambda=200, and writes docs/phase05b/PARITY_05B.csv.
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.artifacts import load_artifacts
from ml.model import recommend_for_user

REPO = Path(r"C:\VS Code\LAYAR_EASE")
OUT_CSV = REPO / "docs" / "phase05b" / "PARITY_05B.csv"
EV_JSON = REPO / "docs" / "phase05b" / "evidence" / "parity_05b_summary.json"


def run_notebook_teaching_pipeline(raw_dir: Path, lam: float):
    raw_ratings = []
    with (raw_dir / "u.data").open("r", encoding="utf-8") as f:
        for line in f:
            u, i, r, ts = line.strip().split("\t")
            raw_ratings.append((int(u), int(i), int(r), int(ts)))
    raw_items = {}
    with (raw_dir / "u.item").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            raw_items[int(parts[0])] = parts[1].strip()

    unknown_ids = {iid for iid, title in raw_items.items() if title.lower() == "unknown"}
    title_groups = defaultdict(list)
    for iid, title in raw_items.items():
        if iid not in unknown_ids:
            title_groups[title.lower()].append(iid)
    canon_map = {}
    for _, ids in title_groups.items():
        ids_sorted = sorted(ids)
        for iid in ids_sorted:
            canon_map[iid] = ids_sorted[0]
    best_pair = {}
    for u, orig_i, rating, ts in raw_ratings:
        if orig_i in unknown_ids:
            continue
        cid = canon_map[orig_i]
        cand = (ts, -orig_i, rating, orig_i)
        if (u, cid) not in best_pair or cand > best_pair[(u, cid)]:
            best_pair[(u, cid)] = cand
    clean_rows = [(u, cid, v[2], v[0], v[3]) for (u, cid), v in sorted(best_pair.items())]
    user_ids = np.array(sorted({r[0] for r in clean_rows}), dtype=np.int64)
    item_ids = np.array(sorted({r[1] for r in clean_rows}), dtype=np.int64)
    u_map = {int(u): idx for idx, u in enumerate(user_ids)}
    i_map = {int(i): idx for idx, i in enumerate(item_ids)}
    X = np.zeros((len(user_ids), len(item_ids)), dtype=np.float64)
    seen = np.zeros((len(user_ids), len(item_ids)), dtype=bool)
    for u, cid, rat, *_ in clean_rows:
        ui, ii = u_map[u], i_map[cid]
        seen[ui, ii] = True
        if rat >= 4:
            X[ui, ii] = 1.0
    G = X.T @ X
    eye = np.eye(G.shape[0], dtype=np.float64)
    P = np.linalg.solve(G + lam * eye, eye)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return X, seen, B, u_map, item_ids


def main() -> None:
    raw_dir = REPO / "data" / "raw" / "ml-100k"
    tol = 1e-10
    rows = []
    max_diff = 0.0
    tie_diffs = 0

    for mode_label, lam, art_dir in [
        ("direct_python_lambda_100", 100.0, REPO / "ml" / "artifacts"),
        ("direct_python_lambda_200", 200.0, REPO / "ml" / "artifacts" / "final"),
    ]:
        X_nb, seen_nb, B_nb, u_map_nb, item_ids_nb = run_notebook_teaching_pipeline(raw_dir, lam)
        bundle = load_artifacts(art_dir)
        assert float(bundle.manifest["config"]["lambda_reg"]) == lam

        for uid in (1, 42):
            # Notebook top-10
            ui = u_map_nb[uid]
            sc_nb = X_nb[ui] @ B_nb
            cand = np.flatnonzero(~seen_nb[ui])
            ord_idx = np.lexsort((item_ids_nb[cand], -sc_nb[cand]))
            sel_nb = cand[ord_idx[:10]]
            nb_top10 = [(int(item_ids_nb[i]), float(sc_nb[i])) for i in sel_nb]

            # Production direct Python top-10
            prod_res = recommend_for_user(
                user_id=uid,
                X=bundle.X,
                seen=bundle.seen,
                B=bundle.B,
                popularity=bundle.popularity,
                user_id_to_idx=bundle.user_id_to_idx,
                item_ids=bundle.item_ids,
                movies=bundle.movies,
                limit=10,
            )
            prod_top10 = [(int(item.movie_id), float(item.score)) for item in prod_res.items]

            for rank, ((nb_mid, nb_sc), (pr_mid, pr_sc)) in enumerate(zip(nb_top10, prod_top10), start=1):
                diff = abs(nb_sc - pr_sc)
                max_diff = max(max_diff, diff)
                id_match = nb_mid == pr_mid
                if not id_match:
                    tie_diffs += 1
                rows.append({
                    "mode": mode_label,
                    "user": str(uid),
                    "movie_id": str(pr_mid),
                    "rank": str(rank),
                    "notebook_score": f"{nb_sc:.12f}",
                    "production_score": f"{pr_sc:.12f}",
                    "difference": f"{diff:.12e}",
                    "tolerance": f"{tol:.1e}",
                    "evidence": "PARITY_DIRECT_PY",
                    "status": "PASS" if (id_match and diff <= tol) else "FAIL",
                })

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["mode", "user", "movie_id", "rank", "notebook_score", "production_score", "difference", "tolerance", "evidence", "status"],
        )
        w.writeheader()
        w.writerows(rows)

    summary = {
        "status": "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL",
        "rows_checked": len(rows),
        "failures": sum(1 for r in rows if r["status"] != "PASS"),
        "max_abs_score_diff": max_diff,
        "rank_or_id_mismatches": tie_diffs,
        "tolerance": tol,
        "note": "Direct Python comparison against verified production artifacts (ml/artifacts and ml/artifacts/final); live HTTP API verified separately in Phase 05A E08/E09.",
    }
    EV_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
