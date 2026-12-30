"""API contract, parity, validation, and error-handling tests for LAYAR FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import create_app
from ml.artifacts import load_artifacts
from ml.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_RESULTS_DIR
from ml.model import recommend_for_user


def _client() -> TestClient:
    app = create_app(
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        results_dir=DEFAULT_RESULTS_DIR,
        data_mode="local",
    )
    return TestClient(app)


def test_health_and_evaluation_endpoints() -> None:
    with _client() as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["data_mode"] == "local"
        assert body["artifacts_loaded"] is True
        assert body["evaluation_loaded"] is True
        assert body["n_users"] == 943
        assert body["n_movies"] == 1663
        assert body["lambda_reg"] == 100.0

        r_eval = client.get("/api/v1/evaluation")
        assert r_eval.status_code == 200
        ev = r_eval.json()
        assert ev["available"] is True
        assert ev["pdf_reproduction_status"] == "MATCH"
        assert round(ev["models"]["ease"]["precision_at_10"]["mean"], 4) == 0.2572
        assert round(ev["models"]["most_popular"]["hit_rate_at_10"]["mean"], 4) == 0.6288
        assert len(ev["history_buckets"]) == 3

        r_folds = client.get("/api/v1/evaluation/folds")
        assert r_folds.status_code == 200
        folds = r_folds.json()
        assert folds["available"] is True
        assert len(folds["folds"]) == 5


def test_cli_to_api_exact_parity_for_users_1_42_685_and_limit_consistency() -> None:
    artifacts = load_artifacts(DEFAULT_ARTIFACTS_DIR)

    with _client() as client:
        for uid, expected_source, expected_top1 in (
            (1, "ease", "Schindler's List"),
            (42, "ease", "The Rock"),
            (685, "most_popular", "Star Wars"),
        ):
            cli_rec = recommend_for_user(
                user_id=uid,
                user_id_to_idx=artifacts.user_id_to_idx,
                item_ids=artifacts.item_ids,
                movies=artifacts.movies,
                X=artifacts.X,
                seen=artifacts.seen,
                B=artifacts.B,
                popularity=artifacts.popularity,
                limit=10,
            )

            r5 = client.get(f"/api/v1/users/{uid}/recommendations?limit=5")
            r10 = client.get(f"/api/v1/users/{uid}/recommendations?limit=10")
            r20 = client.get(f"/api/v1/users/{uid}/recommendations?limit=20")
            assert r5.status_code == 200
            assert r10.status_code == 200
            assert r20.status_code == 200

            d5, d10, d20 = r5.json(), r10.json(), r20.json()
            assert d10["source"] == expected_source
            assert d10["items"][0]["title"] == expected_top1

            # Exact CLI -> API parity
            assert [it["movie_id"] for it in d10["items"]] == [it.movie_id for it in cli_rec.items]
            assert [round(it["score"], 10) for it in d10["items"]] == [
                round(it.score, 10) for it in cli_rec.items
            ]

            # Top-5 consistency across limit=5, 10, 20
            ids_5 = [it["movie_id"] for it in d5["items"]]
            ids_10_prefix = [it["movie_id"] for it in d10["items"][:5]]
            ids_20_prefix = [it["movie_id"] for it in d20["items"][:5]]
            assert len(ids_5) == 5
            assert len(d10["items"]) == 10
            assert len(d20["items"]) == 20
            assert ids_5 == ids_10_prefix == ids_20_prefix

        # Explain User 42 -> The Rock (ID 117): top contributor A Time to Kill
        r_expl = client.get("/api/v1/users/42/explain/117")
        assert r_expl.status_code == 200
        expl = r_expl.json()
        assert expl["source"] == "ease"
        assert expl["top_positive_contributors"][0]["title"] == "A Time to Kill"
        assert abs(expl["total_signed_contribution_sum"] - expl["raw_score"]) < 1e-10

        # Movie & user endpoints
        r_user = client.get("/api/v1/users/42")
        assert r_user.status_code == 200
        assert r_user.json()["rated_count"] == 183
        assert r_user.json()["positive_count"] == 115

        r_ratings = client.get("/api/v1/users/685/ratings")
        assert r_ratings.status_code == 200
        assert r_ratings.json()["total_ratings"] == 20
        assert r_ratings.json()["positive_count"] == 0

        r_movie = client.get("/api/v1/movies/117")
        assert r_movie.status_code == 200
        assert r_movie.json()["title"] == "The Rock"


def test_validation_errors_and_missing_evaluation_state(tmp_path: Path) -> None:
    with _client() as client:
        # Unknown user ID
        r_404 = client.get("/api/v1/users/9999/recommendations?limit=10")
        assert r_404.status_code == 404
        assert "9999" in r_404.json()["detail"]

        # Invalid limit
        r_bad_limit = client.get("/api/v1/users/1/recommendations?limit=7")
        assert r_bad_limit.status_code == 400

        # Unknown movie ID
        r_bad_movie = client.get("/api/v1/movies/99999")
        assert r_bad_movie.status_code == 404

    # Missing evaluation folder -> honest "Evaluasi belum dijalankan" (no fake PDF numbers!)
    app_no_eval = create_app(
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        results_dir=tmp_path / "empty_results",
        data_mode="local",
    )
    with TestClient(app_no_eval) as client_no_eval:
        r_ev = client_no_eval.get("/api/v1/evaluation")
        assert r_ev.status_code == 200
        body = r_ev.json()
        assert body["available"] is False
        assert "Evaluasi belum dijalankan" in (body["message"] or "")
        assert body["models"] is None

        # Missing experiments folder -> honest available=False
        r_exp_missing = client_no_eval.get("/api/v1/evaluation/experiments")
        assert r_exp_missing.status_code == 200
        exp_m = r_exp_missing.json()
        assert exp_m["available"] is False
        assert exp_m["phase02"]["available"] is False
        assert exp_m["phase03"]["available"] is False

    # Actual experiments folder -> returns real saved Phase 02, Phase 03, and Phase 04 data
    with _client() as client:
        r_exp = client.get("/api/v1/evaluation/experiments")
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert exp["available"] is True
        assert exp["active_model"]["lambda_reg"] == 100.0
        assert exp["phase02"]["available"] is True
        assert len(exp["phase02"]["summary"]) == 9
        assert exp["phase03"]["available"] is True
        assert len(exp["phase03"]["comparison_summary"]) == 15
