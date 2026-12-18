"""Idempotent batch importer from local verified LAYAR artifacts into Supabase PostgreSQL.

Uses Supabase PostgREST upsert (`Prefer: resolution=merge-duplicates`) in safe batches.
Supports `--dry-run` for local verification without requiring remote credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import httpx

from ml.artifacts import LoadedArtifacts, load_artifacts
from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    GENRE_LABELS_ID,
    POSITIVE_THRESHOLD,
)
from ml.tmdb import load_metadata_cache


def chunked(items: list[dict], batch_size: int) -> Iterable[list[dict]]:
    """Yield fixed-size chunks from a list."""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def build_supabase_payloads(
    artifacts: LoadedArtifacts,
    results_dir: Path,
    metadata_cache_path: Path | None = None,
) -> dict[str, list[dict]]:
    """Construct idempotent row payloads for all 9 LAYAR Supabase tables."""
    # 1. users (no demographics!)
    users_rows: list[dict] = []
    for uid in artifacts.user_ids.tolist():
        u_idx = artifacts.user_id_to_idx[uid]
        users_rows.append(
            {
                "user_id": int(uid),
                "rated_count": int(artifacts.seen[u_idx].sum()),
                "positive_count": int((artifacts.X[u_idx] > 0.0).sum()),
            }
        )

    # 2. genres
    genres_rows: list[dict] = []
    genre_name_to_id: dict[str, int] = {}
    for g_idx, g_name in enumerate(artifacts.genre_names):
        genre_name_to_id[g_name] = g_idx
        genres_rows.append(
            {
                "genre_id": g_idx,
                "name": g_name,
                "label_id": GENRE_LABELS_ID.get(g_name, g_name),
            }
        )

    # 3. movies & movie_genres
    movies_rows: list[dict] = []
    movie_genres_rows: list[dict] = []
    for mid in artifacts.item_ids.tolist():
        m = artifacts.movies[mid]
        i_idx = artifacts.item_id_to_idx[mid]
        movies_rows.append(
            {
                "movie_id": m.movie_id,
                "title": m.title,
                "raw_title": m.raw_title,
                "year": m.year,
                "release_date": m.release_date,
                "imdb_url": m.imdb_url,
                "popularity_count": int(artifacts.popularity[i_idx]),
                "merged_original_ids": m.merged_original_ids,
            }
        )
        for g_name in m.genres:
            if g_name in genre_name_to_id:
                movie_genres_rows.append(
                    {
                        "movie_id": m.movie_id,
                        "genre_id": genre_name_to_id[g_name],
                    }
                )

    # 4. ratings
    ratings_rows: list[dict] = []
    for uid in artifacts.user_ids.tolist():
        for rec in artifacts.ratings_by_user.get(uid, []):
            ratings_rows.append(
                {
                    "user_id": rec.user_id,
                    "movie_id": rec.movie_id,
                    "rating": rec.rating,
                    "timestamp": rec.timestamp,
                    "original_item_id": rec.original_item_id,
                }
            )

    # 5. movie_metadata (optional cached TMDB)
    metadata_rows: list[dict] = []
    if metadata_cache_path and metadata_cache_path.exists():
        cache = load_metadata_cache(metadata_cache_path)
        for mid in sorted(cache.keys()):
            if mid not in artifacts.movies:
                continue
            rec = cache[mid]
            metadata_rows.append(
                {
                    "movie_id": rec.movie_id,
                    "tmdb_id": rec.tmdb_id,
                    "match_status": rec.match_status,
                    "poster_path": rec.poster_path,
                    "backdrop_path": rec.backdrop_path,
                    "overview": rec.overview,
                    "trailer_url": rec.trailer_url,
                    "tmdb_title": rec.tmdb_title,
                    "tmdb_release_year": rec.tmdb_release_year,
                    "attribution": rec.attribution,
                }
            )

    # 6. model_versions (deterministic version_id from artifact hashes)
    manifest = artifacts.manifest
    version_seed = json.dumps(
        {
            "schema": manifest.get("schema_version"),
            "artifact_hashes": manifest.get("artifact_hashes"),
            "config": manifest.get("config"),
        },
        sort_keys=True,
    )
    version_id = f"ease-v1-{hashlib.sha256(version_seed.encode('utf-8')).hexdigest()[:12]}"
    dims = manifest["dimensions"]
    model_versions_rows = [
        {
            "version_id": version_id,
            "schema_version": manifest["schema_version"],
            "lambda_reg": float(manifest["config"]["lambda_reg"]),
            "n_users": int(dims["n_users"]),
            "n_items": int(dims["n_items"]),
            "n_clean_ratings": int(dims["n_clean_ratings"]),
            "n_positive_ratings": int(dims["n_positive_ratings"]),
            "input_hashes": manifest.get("input_hashes", {}),
            "artifact_hashes": manifest.get("artifact_hashes", {}),
            "id_order_hashes": manifest.get("id_order_hashes", {}),
            "dependencies": manifest.get("dependencies", {}),
            "is_active": True,
        }
    ]

    # 7 & 8. evaluation_results & fold_results
    evaluation_rows: list[dict] = []
    fold_rows: list[dict] = []
    summary_path = results_dir / "ringkasan.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = summary["config"]
        eval_seed_str = json.dumps(
            {
                "version_id": version_id,
                "seed": cfg["seed"],
                "n_folds": cfg["n_folds"],
                "top_k": cfg["top_k"],
                "lambda_reg": cfg["lambda_reg"],
            },
            sort_keys=True,
        )
        eval_id = f"eval-5fold-{hashlib.sha256(eval_seed_str.encode('utf-8')).hexdigest()[:12]}"
        evaluation_rows.append(
            {
                "eval_id": eval_id,
                "model_version_id": version_id,
                "seed": int(cfg["seed"]),
                "n_folds": int(cfg["n_folds"]),
                "top_k": int(cfg["top_k"]),
                "lambda_reg": float(cfg["lambda_reg"]),
                "total_evaluated_user_fold_pairs": int(summary["total_evaluated_user_fold_pairs"]),
                "ease_beats_most_popular_all_folds": bool(
                    summary["ease_beats_most_popular_all_folds"]
                ),
                "pdf_reproduction_status": summary["pdf_diagnostic"]["reproduction_status"],
                "ease_metrics": summary["models"]["ease"],
                "most_popular_metrics": summary["models"]["most_popular"],
                "deltas_ease_minus_most_popular": summary["deltas_ease_minus_most_popular"],
                "history_buckets": summary["history_buckets"],
                "summary_json": summary,
                "is_latest": True,
            }
        )
        for f in summary.get("folds", []):
            fold_rows.append(
                {
                    "eval_id": eval_id,
                    "fold": int(f["fold"]),
                    "train_ratings": int(f["train_ratings"]),
                    "test_ratings": int(f["test_ratings"]),
                    "test_positives": int(f["test_positives"]),
                    "evaluated_users": int(f["evaluated_users"]),
                    "excluded_users": int(f["excluded_users"]),
                    "ease_precision_at_10": float(f["ease_precision_at_10"]),
                    "ease_recall_at_10": float(f["ease_recall_at_10"]),
                    "ease_ndcg_at_10": float(f["ease_ndcg_at_10"]),
                    "ease_hit_rate_at_10": float(f["ease_hit_rate_at_10"]),
                    "most_popular_precision_at_10": float(f["most_popular_precision_at_10"]),
                    "most_popular_recall_at_10": float(f["most_popular_recall_at_10"]),
                    "most_popular_ndcg_at_10": float(f["most_popular_ndcg_at_10"]),
                    "most_popular_hit_rate_at_10": float(f["most_popular_hit_rate_at_10"]),
                }
            )

    return {
        "users": users_rows,
        "genres": genres_rows,
        "movies": movies_rows,
        "movie_genres": movie_genres_rows,
        "ratings": ratings_rows,
        "movie_metadata": metadata_rows,
        "model_versions": model_versions_rows,
        "evaluation_results": evaluation_rows,
        "fold_results": fold_rows,
    }


TABLE_CONFLICT_KEYS: dict[str, str] = {
    "users": "user_id",
    "genres": "genre_id",
    "movies": "movie_id",
    "movie_genres": "movie_id,genre_id",
    "ratings": "user_id,movie_id",
    "movie_metadata": "movie_id",
    "model_versions": "version_id",
    "evaluation_results": "eval_id",
    "fold_results": "eval_id,fold",
}

IMPORT_ORDER: tuple[str, ...] = (
    "users",
    "genres",
    "movies",
    "movie_genres",
    "ratings",
    "movie_metadata",
    "model_versions",
    "evaluation_results",
    "fold_results",
)


def push_payloads_to_supabase(
    payloads: dict[str, list[dict]],
    supabase_url: str,
    service_role_key: str,
    batch_size: int = 1000,
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Upsert prepared table payloads idempotently into Supabase REST API in batches."""
    base = supabase_url.rstrip("/")
    headers = {
        "apikey": service_role_key,
        "Authorization": f"Bearer {service_role_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal",
    }

    owned = client is None
    http_client = client or httpx.Client(timeout=30.0)
    upserted_counts: dict[str, int] = {}

    try:
        for table in IMPORT_ORDER:
            rows = payloads.get(table, [])
            if not rows:
                upserted_counts[table] = 0
                continue
            on_conflict = TABLE_CONFLICT_KEYS[table]
            total = 0
            for batch in chunked(rows, batch_size):
                resp = http_client.post(
                    f"{base}/rest/v1/{table}",
                    params={"on_conflict": on_conflict},
                    headers=headers,
                    json=batch,
                )
                resp.raise_for_status()
                total += len(batch)
            upserted_counts[table] = total
    finally:
        if owned:
            http_client.close()

    return upserted_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Importer batch idempotent untuk data & evaluasi LAYAR ke Supabase PostgreSQL."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--metadata-cache",
        type=Path,
        default=DEFAULT_PROCESSED_DATA_DIR / "tmdb_metadata.json",
    )
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validasi dan hitung batch tanpa mengirim data ke server Supabase.",
    )
    args = parser.parse_args()

    artifacts = load_artifacts(args.artifacts_dir)
    payloads = build_supabase_payloads(
        artifacts=artifacts,
        results_dir=args.results_dir,
        metadata_cache_path=args.metadata_cache,
    )
    row_counts = {table: len(payloads[table]) for table in IMPORT_ORDER}

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "positive_threshold": POSITIVE_THRESHOLD,
                    "batch_size": args.batch_size,
                    "prepared_row_counts": row_counts,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    supabase_url = os.getenv("SUPABASE_URL", "").strip()
    service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not supabase_url or not service_role_key:
        raise SystemExit(
            "SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY wajib disetel untuk impor live. "
            "Gunakan --dry-run untuk memverifikasi payload secara lokal."
        )

    counts = push_payloads_to_supabase(
        payloads=payloads,
        supabase_url=supabase_url,
        service_role_key=service_role_key,
        batch_size=args.batch_size,
    )
    print(json.dumps({"mode": "live_upsert", "upserted_row_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
