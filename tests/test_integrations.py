"""Stage E integration tests: TMDB exact matching, Supabase payloads, honest failure, and local-vs-Supabase parity."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from apps.api.main import create_app
from apps.api.store import LocalDataStore
from apps.api.supabase_store import SupabaseDataStore
from ml.artifacts import load_artifacts
from ml.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_RESULTS_DIR
from ml.data import MovieRecord
from ml.supabase_sync import build_supabase_payloads
from ml.tmdb import (
    MovieMetadataRecord,
    extract_youtube_trailer_url,
    save_metadata_cache,
    select_verified_tmdb_match,
)


def test_tmdb_exact_matching_handles_verified_ambiguous_and_not_found() -> None:
    movie = MovieRecord(
        movie_id=117,
        title="The Rock",
        raw_title="Rock, The (1996)",
        year=1996,
        release_date="07-Jun-1996",
        imdb_url="",
        genres=["Action", "Adventure", "Thriller"],
        genres_id=["Aksi", "Petualangan", "Thriller"],
        merged_original_ids=[117],
    )

    # 1. Exact single match -> verified
    status, match = select_verified_tmdb_match(
        movie,
        [
            {"id": 9802, "title": "The Rock", "original_title": "The Rock", "release_date": "1996-06-07"},
            {"id": 9999, "title": "The Rock", "original_title": "The Rock", "release_date": "2010-01-01"},
        ],
    )
    assert status == "verified"
    assert match is not None and match["id"] == 9802

    # 2. Multiple identical (title, year) matches -> ambiguous (never guesses!)
    status_amb, match_amb = select_verified_tmdb_match(
        movie,
        [
            {"id": 1, "title": "The Rock", "original_title": "The Rock", "release_date": "1996-06-07"},
            {"id": 2, "title": "The Rock", "original_title": "The Rock", "release_date": "1996-09-10"},
        ],
    )
    assert status_amb == "ambiguous"
    assert match_amb is None

    # 3. Wrong year / mismatch -> not_found (never borrows another poster!)
    status_nf, match_nf = select_verified_tmdb_match(
        movie,
        [{"id": 55, "title": "The Rock Returns", "original_title": "The Rock Returns", "release_date": "1996-01-01"}],
    )
    assert status_nf == "not_found"
    assert match_nf is None

    # Trailer extraction prioritizes official YouTube Trailer
    trailer = extract_youtube_trailer_url(
        {
            "results": [
                {"id": "b", "site": "YouTube", "type": "Teaser", "key": "aaa", "official": True},
                {"id": "c", "site": "YouTube", "type": "Trailer", "key": "unofficial1", "official": False},
                {"id": "a", "site": "YouTube", "type": "Trailer", "key": "official99", "official": True},
            ]
        }
    )
    assert trailer == "https://www.youtube.com/watch?v=official99"


def test_tmdb_cache_does_not_affect_ease_scores_or_ranking(tmp_path: Path) -> None:
    cache_path = tmp_path / "tmdb_metadata.json"
    save_metadata_cache(
        {
            117: MovieMetadataRecord(
                movie_id=117,
                tmdb_id=9802,
                match_status="verified",
                poster_path="/poster117.jpg",
                backdrop_path="/backdrop117.jpg",
                overview="Sinopsis terverifikasi untuk The Rock.",
                trailer_url="https://www.youtube.com/watch?v=test",
                tmdb_title="The Rock",
                tmdb_release_year=1996,
            ),
            393: MovieMetadataRecord(
                movie_id=393,
                tmdb_id=None,
                match_status="ambiguous",
                poster_path=None,
                backdrop_path=None,
                overview=None,
                trailer_url=None,
                tmdb_title=None,
                tmdb_release_year=None,
            ),
        },
        cache_path,
    )

    store_plain = LocalDataStore(
        data_mode="local",
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        results_dir=DEFAULT_RESULTS_DIR,
        metadata_cache_path=tmp_path / "nonexistent.json",
    )
    store_plain.load()

    store_tmdb = LocalDataStore(
        data_mode="local",
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        results_dir=DEFAULT_RESULTS_DIR,
        metadata_cache_path=cache_path,
    )
    store_tmdb.load()

    rec_plain = store_plain.get_recommendations(42, limit=10)
    rec_tmdb = store_tmdb.get_recommendations(42, limit=10)

    # Scores & ranking order must be 100% identical regardless of TMDB cache
    assert [it["movie_id"] for it in rec_plain["items"]] == [it["movie_id"] for it in rec_tmdb["items"]]
    assert [it["score"] for it in rec_plain["items"]] == [it["score"] for it in rec_tmdb["items"]]

    # Verified item exposes TMDB metadata + attribution; ambiguous item returns None
    top1 = rec_tmdb["items"][0]
    assert top1["movie_id"] == 117
    assert top1["metadata"] is not None
    assert top1["metadata"]["poster_url"] == "https://image.tmdb.org/t/p/w500/poster117.jpg"
    assert "TMDB" in top1["metadata"]["attribution"]

    rank2 = rec_tmdb["items"][1]
    assert rank2["movie_id"] == 393
    assert rank2["metadata"] is None


def test_supabase_payloads_and_local_vs_supabase_adapter_parity() -> None:
    """Prove SupabaseDataStore produces identical recommendations & explanations as LocalDataStore."""
    artifacts = load_artifacts(DEFAULT_ARTIFACTS_DIR)
    payloads = build_supabase_payloads(artifacts, DEFAULT_RESULTS_DIR)

    # Verify payload completeness and zero demographic columns in users
    assert len(payloads["users"]) == 943
    assert set(payloads["users"][0].keys()) == {"user_id", "rated_count", "positive_count"}
    assert len(payloads["movies"]) == 1663
    assert len(payloads["ratings"]) == 99684
    assert len(payloads["evaluation_results"]) == 1
    assert len(payloads["fold_results"]) == 5

    # In-process PostgREST mock transport backed by the exact built payloads
    ratings_by_user: dict[int, list[dict]] = {}
    for row in payloads["ratings"]:
        ratings_by_user.setdefault(int(row["user_id"]), []).append(row)
    users_set = {int(u["user_id"]) for u in payloads["users"]}

    def handler(request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        params = dict(request.url.params)
        if table == "genres":
            return httpx.Response(200, json=payloads["genres"])
        if table == "movie_genres":
            return httpx.Response(200, json=payloads["movie_genres"])
        if table == "movies":
            return httpx.Response(200, json=payloads["movies"])
        if table == "movie_metadata":
            return httpx.Response(200, json=payloads["movie_metadata"])
        if table == "evaluation_results":
            return httpx.Response(200, json=payloads["evaluation_results"])
        if table == "users":
            uid_filter = params.get("user_id", "")
            uid = int(uid_filter.replace("eq.", ""))
            return httpx.Response(200, json=[{"user_id": uid}] if uid in users_set else [])
        if table == "ratings":
            uid_filter = params.get("user_id", "")
            uid = int(uid_filter.replace("eq.", ""))
            return httpx.Response(200, json=ratings_by_user.get(uid, []))
        return httpx.Response(404, json={"message": f"Unknown table {table}"})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    sb_store = SupabaseDataStore(
        supabase_url="https://mock.supabase.local",
        service_role_key="mock-service-role-key",
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        http_client=mock_client,
    )
    sb_store.load()

    local_store = LocalDataStore(
        data_mode="local",
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        results_dir=DEFAULT_RESULTS_DIR,
    )
    local_store.load()

    # Exact parity across IDs 1, 42, and 685
    for uid in (1, 42, 685):
        local_rec = local_store.get_recommendations(uid, limit=10)
        sb_rec = sb_store.get_recommendations(uid, limit=10)
        assert sb_rec["source"] == local_rec["source"]
        assert sb_rec["seen_count"] == local_rec["seen_count"]
        assert sb_rec["positive_count"] == local_rec["positive_count"]
        assert [it["movie_id"] for it in sb_rec["items"]] == [
            it["movie_id"] for it in local_rec["items"]
        ]
        assert [round(it["score"], 12) for it in sb_rec["items"]] == [
            round(it["score"], 12) for it in local_rec["items"]
        ]

        top_mid = local_rec["items"][0]["movie_id"]
        local_expl = local_store.get_explanation(uid, top_mid)
        sb_expl = sb_store.get_explanation(uid, top_mid)
        assert round(sb_expl["raw_score"], 12) == round(local_expl["raw_score"], 12)
        assert sb_expl["top_positive_contributors"] == local_expl["top_positive_contributors"]

        assert sb_store.get_user_summary(uid) == local_store.get_user_summary(uid)

    # Test API app with SupabaseDataStore override
    app_sb = create_app(store_override=sb_store)
    with TestClient(app_sb) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["data_mode"] == "supabase"
        assert r_health.json()["artifacts_loaded"] is True
        r_404 = client.get("/api/v1/users/9999/recommendations")
        assert r_404.status_code == 404


def test_supabase_mode_reports_honest_error_when_credentials_missing() -> None:
    sb_unconfigured = SupabaseDataStore(
        supabase_url="",
        service_role_key="",
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
    )
    sb_unconfigured.load()

    app = create_app(store_override=sb_unconfigured)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "degraded"
        assert body["data_mode"] == "supabase"
        assert body["artifacts_loaded"] is False
        assert "SUPABASE_URL" in (body["error"] or "")

        r_rec = client.get("/api/v1/users/1/recommendations")
        assert r_rec.status_code == 503
        assert "SUPABASE_URL" in r_rec.json()["detail"]
