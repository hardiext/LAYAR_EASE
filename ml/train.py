"""CLI entrypoint to clean MovieLens 100K, train full demo EASE model, and export verified artifacts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ml.artifacts import load_artifacts, save_artifacts
from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DATA_DIR,
    DEFAULT_RAW_DATA_DIR,
    LAMBDA_REG,
    PDF_REFERENCE_DATA_STATS,
)
from ml.data import load_movielens_100k, save_processed_dataset
from ml.model import explain_recommendation, fit_ease, fit_most_popular, recommend_for_user


def run_training_pipeline(
    raw_dir: Path = DEFAULT_RAW_DATA_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    lambda_reg: float = LAMBDA_REG,
) -> dict:
    """Run cleaning, full-data demo training, artifact export, and reload verification."""
    dataset = load_movielens_100k(raw_dir)
    save_processed_dataset(dataset, processed_dir)

    B = fit_ease(dataset.X, reg=lambda_reg)
    popularity = fit_most_popular(dataset.X)

    manifest_path = save_artifacts(
        dataset=dataset,
        B=B,
        popularity=popularity,
        artifacts_dir=artifacts_dir,
        lambda_reg=lambda_reg,
    )

    # Immediately verify artifacts can be reloaded cleanly with full integrity checks
    loaded = load_artifacts(artifacts_dir)

    stats = dataset.stats
    actual_vs_pdf = {
        "raw_ratings": (stats.raw_ratings, PDF_REFERENCE_DATA_STATS["raw_ratings"]),
        "raw_users": (stats.raw_users, PDF_REFERENCE_DATA_STATS["raw_users"]),
        "raw_items": (stats.raw_items, PDF_REFERENCE_DATA_STATS["raw_items"]),
        "after_unknown_removed_ratings": (
            stats.after_unknown_removed_ratings,
            PDF_REFERENCE_DATA_STATS["after_unknown_removed_ratings"],
        ),
        "clean_ratings": (stats.clean_ratings, PDF_REFERENCE_DATA_STATS["clean_ratings"]),
        "clean_items": (stats.clean_items, PDF_REFERENCE_DATA_STATS["clean_items"]),
        "positive_ratings": (stats.positive_ratings, PDF_REFERENCE_DATA_STATS["positive_ratings"]),
        "rating_1": (stats.rating_distribution["1"], PDF_REFERENCE_DATA_STATS["rating_1"]),
        "rating_2": (stats.rating_distribution["2"], PDF_REFERENCE_DATA_STATS["rating_2"]),
        "rating_3": (stats.rating_distribution["3"], PDF_REFERENCE_DATA_STATS["rating_3"]),
        "rating_4": (stats.rating_distribution["4"], PDF_REFERENCE_DATA_STATS["rating_4"]),
        "rating_5": (stats.rating_distribution["5"], PDF_REFERENCE_DATA_STATS["rating_5"]),
    }
    pdf_data_match = all(actual == ref for actual, ref in actual_vs_pdf.values())

    sample_users = {}
    for uid in (1, 42, 685):
        if uid in loaded.user_id_to_idx:
            rec = recommend_for_user(
                user_id=uid,
                user_id_to_idx=loaded.user_id_to_idx,
                item_ids=loaded.item_ids,
                movies=loaded.movies,
                X=loaded.X,
                seen=loaded.seen,
                B=loaded.B,
                popularity=loaded.popularity,
                limit=5,
            )
            top_item = rec.items[0] if rec.items else None
            expl = (
                explain_recommendation(
                    user_id=uid,
                    movie_id=top_item.movie_id,
                    user_id_to_idx=loaded.user_id_to_idx,
                    item_id_to_idx=loaded.item_id_to_idx,
                    item_ids=loaded.item_ids,
                    movies=loaded.movies,
                    X=loaded.X,
                    B=loaded.B,
                    popularity=loaded.popularity,
                )
                if top_item
                else None
            )
            sample_users[str(uid)] = {
                "source": rec.source,
                "seen_count": rec.seen_count,
                "positive_count": rec.positive_count,
                "top_5": [
                    {
                        "rank": it.rank,
                        "movie_id": it.movie_id,
                        "title": it.title,
                        "year": it.year,
                        "score": round(it.score, 6),
                        "popularity_count": it.popularity_count,
                    }
                    for it in rec.items
                ],
                "top_1_explanation": asdict(expl) if expl else None,
            }

    return {
        "manifest_path": str(manifest_path),
        "cleaning_stats": asdict(stats),
        "pdf_data_comparison": {
            k: {"actual": a, "pdf_reference": r, "delta": a - r}
            for k, (a, r) in actual_vs_pdf.items()
        },
        "pdf_data_reproduction_status": "MATCH" if pdf_data_match else "DIFF",
        "sample_users": sample_users,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bersihkan MovieLens 100K, latih model demo EASE, dan ekspor artefak terverifikasi."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--lambda-reg", type=float, default=LAMBDA_REG)
    args = parser.parse_args()

    summary = run_training_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        lambda_reg=args.lambda_reg,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
