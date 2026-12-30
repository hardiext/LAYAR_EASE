"""Tests for isolated final demonstration model selection (ml/select_final_model.py)."""

from __future__ import annotations

from pathlib import Path

from ml.artifacts import load_artifacts
from ml.data import clean_and_deduplicate
from ml.select_final_model import select_and_train_final_model


def test_select_and_train_final_model_isolated_artifacts(tmp_path: Path) -> None:
    """Verify internal CV selects a candidate lambda and saves verified isolated final artifacts."""
    raw_items = [
        {
            "item_id": i,
            "raw_title": f"Film {i} (1995)",
            "release_date": "01-Jan-1995",
            "imdb_url": "",
            "genres": ["Drama"],
        }
        for i in range(1, 21)
    ]
    raw_ratings = []
    for u in range(1, 11):
        for offset in range(14):
            mid = ((u * 2 + offset) % 20) + 1
            rating = 5 if offset < 9 else 2
            raw_ratings.append((u, mid, rating, 1000 + offset))

    ds = clean_and_deduplicate(raw_items, raw_ratings, ["unknown", "Drama"])
    final_dir = tmp_path / "artifacts_final"
    out_dir = tmp_path / "phase04"

    report = select_and_train_final_model(
        dataset=ds,
        final_artifacts_dir=final_dir,
        output_dir=out_dir,
        candidate_lambdas=(10.0, 100.0, 500.0),
        n_folds=3,
        seed=142,
    )

    assert report["selected_lambda"] in (10.0, 100.0, 500.0)
    assert report["training_interaction_count"] == ds.stats.clean_ratings
    assert (out_dir / "final_model_selection.json").exists()

    loaded = load_artifacts(final_dir)
    assert float(loaded.manifest["config"]["lambda_reg"]) == report["selected_lambda"]
