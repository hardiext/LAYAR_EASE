"""Supabase PostgreSQL runtime data adapter for LAYAR API.

Selected explicitly via LAYAR_DATA_MODE=supabase.
Loads catalog, user ratings, optional cached movie_metadata, and evaluation results from
Supabase PostgREST while keeping EASE scoring identical to LocalDataStore via ml.model.
Never silently falls back to fake data if Supabase credentials are missing or queries fail.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

from ml.artifacts import ArtifactValidationError, LoadedArtifacts, load_artifacts
from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    GENRE_LABELS_ID,
    POSITIVE_THRESHOLD,
)
from ml.data import MovieRecord, RatingRecord, build_interaction_matrices
from ml.model import explain_recommendation, fit_most_popular, recommend_for_user
from ml.tmdb import TMDB_ATTRIBUTION, MovieMetadataRecord


@dataclass
class SupabaseDataStore:
    """Read-only API store backed by Supabase PostgreSQL + verified local EASE weight matrix B."""

    supabase_url: str
    service_role_key: str
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    data_mode: str = "supabase"
    http_client: httpx.Client | None = None

    artifacts: LoadedArtifacts | None = None
    artifact_error: str | None = None
    evaluation_summary: dict | None = None
    evaluation_error: str | None = None
    metadata_by_movie: dict[int, MovieMetadataRecord] = field(default_factory=dict)

    _movies: dict[int, MovieRecord] = field(default_factory=dict)
    _item_ids: np.ndarray | None = None
    _item_id_to_idx: dict[int, int] = field(default_factory=dict)
    _popularity: np.ndarray | None = None

    def _headers(self) -> dict[str, str]:
        return {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
            "Accept": "application/json",
        }

    def _get(self, table: str, params: dict[str, str] | None = None) -> list[dict]:
        base = self.supabase_url.rstrip("/")
        query_params = dict(params or {})
        has_explicit_limit = "limit" in query_params
        page_size = 1000
        offset = 0
        collected: list[dict] = []

        owned = self.http_client is None
        client = self.http_client or httpx.Client(timeout=20.0)
        try:
            while True:
                headers = self._headers()
                if not has_explicit_limit:
                    headers["Range-Unit"] = "items"
                    headers["Range"] = f"{offset}-{offset + page_size - 1}"
                    headers["Prefer"] = "count=exact"

                resp = client.get(
                    f"{base}/rest/v1/{table}",
                    params=query_params,
                    headers=headers,
                )
                # PostgREST returns 416 when offset >= total rows on an empty trailing page
                if resp.status_code == 416 and offset > 0:
                    break
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise TypeError(f"Respons Supabase untuk tabel '{table}' bukan list JSON.")
                collected.extend(data)

                if has_explicit_limit or len(data) == 0 or len(data) != page_size:
                    break

                content_range = resp.headers.get("content-range", "")
                if "/" in content_range:
                    range_part, total_part = content_range.split("/", 1)
                    if total_part.isdigit() and "-" in range_part:
                        end_idx = int(range_part.split("-", 1)[1])
                        if end_idx + 1 >= int(total_part):
                            break

                offset += len(data)
            return collected
        finally:
            if owned:
                client.close()

    def load(self) -> None:
        """Verify Supabase credentials, load B matrix, catalog, metadata cache, and evaluation."""
        if not self.supabase_url.strip() or not self.service_role_key.strip():
            self.artifacts = None
            self.artifact_error = (
                "Mode 'supabase' aktif tetapi SUPABASE_URL atau SUPABASE_SERVICE_ROLE_KEY "
                "belum disetel. Setel kedua variabel di backend atau gunakan LAYAR_DATA_MODE=local."
            )
            self.evaluation_error = self.artifact_error
            return

        try:
            # Verified local B matrix & ID ordering manifest (EASE weights stay strictly consistent)
            self.artifacts = load_artifacts(self.artifacts_dir)
        except ArtifactValidationError as exc:
            self.artifacts = None
            self.artifact_error = (
                f"Gagal memuat matriks bobot EASE untuk mode Supabase: {exc}"
            )
            return

        try:
            genres_rows = self._get("genres", {"select": "genre_id,name,label_id", "order": "genre_id.asc"})
            genre_by_id = {int(g["genre_id"]): str(g["name"]) for g in genres_rows}
            genre_label_by_id = {
                int(g["genre_id"]): str(g.get("label_id") or GENRE_LABELS_ID.get(str(g["name"]), str(g["name"])))
                for g in genres_rows
            }

            mg_rows = self._get("movie_genres", {"select": "movie_id,genre_id", "order": "movie_id.asc,genre_id.asc"})
            genres_by_movie: dict[int, list[int]] = {}
            for row in mg_rows:
                genres_by_movie.setdefault(int(row["movie_id"]), []).append(int(row["genre_id"]))

            movie_rows = self._get(
                "movies",
                {
                    "select": "movie_id,title,raw_title,year,release_date,imdb_url,popularity_count,merged_original_ids",
                    "order": "movie_id.asc",
                },
            )
            if not movie_rows:
                raise RuntimeError("Tabel 'movies' di Supabase kosong. Jalankan importer terlebih dahulu.")

            movies: dict[int, MovieRecord] = {}
            ids_list: list[int] = []
            pop_list: list[int] = []
            for m in movie_rows:
                mid = int(m["movie_id"])
                g_ids = sorted(genres_by_movie.get(mid, []))
                g_names = [genre_by_id[gid] for gid in g_ids if gid in genre_by_id]
                g_labels = [genre_label_by_id[gid] for gid in g_ids if gid in genre_label_by_id]
                movies[mid] = MovieRecord(
                    movie_id=mid,
                    title=str(m["title"]),
                    raw_title=str(m["raw_title"]),
                    year=int(m["year"]) if m.get("year") is not None else None,
                    release_date=str(m.get("release_date") or ""),
                    imdb_url=str(m.get("imdb_url") or ""),
                    genres=g_names,
                    genres_id=g_labels,
                    merged_original_ids=[int(x) for x in (m.get("merged_original_ids") or [])],
                )
                ids_list.append(mid)
                pop_list.append(int(m.get("popularity_count") or 0))

            item_ids = np.array(ids_list, dtype=np.int64)
            if not np.array_equal(item_ids, self.artifacts.item_ids):
                raise RuntimeError(
                    "Urutan movie_id di Supabase tidak cocok dengan manifest artefak EASE."
                )

            self._movies = movies
            self._item_ids = item_ids
            self._item_id_to_idx = {int(mid): idx for idx, mid in enumerate(item_ids)}
            self._popularity = np.array(pop_list, dtype=np.int64)

            # Optional TMDB metadata table
            meta_rows = self._get("movie_metadata", {"select": "*"})
            self.metadata_by_movie = {}
            for mr in meta_rows:
                rec = MovieMetadataRecord(
                    movie_id=int(mr["movie_id"]),
                    tmdb_id=int(mr["tmdb_id"]) if mr.get("tmdb_id") is not None else None,
                    match_status=str(mr.get("match_status") or "unmatched"),
                    poster_path=mr.get("poster_path"),
                    backdrop_path=mr.get("backdrop_path"),
                    overview=mr.get("overview"),
                    trailer_url=mr.get("trailer_url"),
                    tmdb_title=mr.get("tmdb_title"),
                    tmdb_release_year=(
                        int(mr["tmdb_release_year"])
                        if mr.get("tmdb_release_year") is not None
                        else None
                    ),
                    attribution=str(mr.get("attribution") or TMDB_ATTRIBUTION),
                    fetched_at=str(mr.get("fetched_at") or ""),
                )
                self.metadata_by_movie[rec.movie_id] = rec

            self.artifact_error = None
        except (httpx.HTTPError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            self.artifacts = None
            self.artifact_error = f"Gagal memuat data katalog dari Supabase: {exc}"
            return

        self.reload_evaluation()

    def reload_evaluation(self) -> None:
        """Load latest 5-fold evaluation summary from Supabase `evaluation_results`."""
        try:
            rows = self._get(
                "evaluation_results",
                {"select": "summary_json", "is_latest": "eq.true", "limit": "1"},
            )
            if not rows or not rows[0].get("summary_json"):
                self.evaluation_summary = None
                self.evaluation_error = "Evaluasi belum diimpor ke Supabase (tabel evaluation_results kosong)."
                return
            self.evaluation_summary = dict(rows[0]["summary_json"])
            self.evaluation_error = None
        except (httpx.HTTPError, RuntimeError, TypeError, ValueError) as exc:
            self.evaluation_summary = None
            self.evaluation_error = f"Gagal membaca hasil evaluasi dari Supabase: {exc}"

    def _require_ready(self) -> tuple[LoadedArtifacts, np.ndarray, np.ndarray]:
        if self.artifacts is None or self._item_ids is None or self._popularity is None:
            raise RuntimeError(
                self.artifact_error or "Adapter Supabase belum siap."
            )
        return self.artifacts, self._item_ids, self._popularity

    def _metadata_dict(self, movie_id: int) -> dict | None:
        rec = self.metadata_by_movie.get(movie_id)
        return rec.to_api_dict() if rec is not None else None

    def _fetch_user_and_ratings(self, user_id: int) -> list[RatingRecord]:
        try:
            user_rows = self._get("users", {"select": "user_id", "user_id": f"eq.{user_id}", "limit": "1"})
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Gagal mengakses tabel users Supabase: {exc}") from exc
        if not user_rows:
            raise KeyError(f"ID pengguna {user_id} tidak ditemukan dalam dataset MovieLens 100K.")

        try:
            rating_rows = self._get(
                "ratings",
                {
                    "select": "user_id,movie_id,rating,timestamp,original_item_id",
                    "user_id": f"eq.{user_id}",
                },
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Gagal mengakses tabel ratings Supabase: {exc}") from exc

        return [
            RatingRecord(
                user_id=int(r["user_id"]),
                movie_id=int(r["movie_id"]),
                rating=int(r["rating"]),
                timestamp=int(r["timestamp"]),
                original_item_id=int(r["original_item_id"]),
            )
            for r in rating_rows
        ]

    def get_user_summary(self, user_id: int) -> dict:
        _, item_ids, _ = self._require_ready()
        ratings = self._fetch_user_and_ratings(user_id)
        rated_count = len(ratings)
        positive_count = sum(1 for r in ratings if r.rating >= POSITIVE_THRESHOLD)
        non_positive_count = rated_count - positive_count
        available_candidates = int(len(item_ids) - rated_count)

        dist = {str(r): 0 for r in range(1, 6)}
        genre_counter: Counter[str] = Counter()
        for rec in ratings:
            dist[str(rec.rating)] = dist.get(str(rec.rating), 0) + 1
            if rec.rating >= POSITIVE_THRESHOLD:
                movie = self._movies[rec.movie_id]
                for g in movie.genres_id:
                    genre_counter[g] += 1

        top_genres = [
            {"genre": g, "count": int(cnt)} for g, cnt in genre_counter.most_common(5)
        ]
        src, src_label = (
            ("ease", "EASE") if positive_count > 0 else ("most_popular", "Berdasarkan popularitas")
        )
        return {
            "user_id": user_id,
            "rated_count": rated_count,
            "positive_count": positive_count,
            "non_positive_count": non_positive_count,
            "available_candidates": available_candidates,
            "recommendation_source": src,
            "recommendation_source_label": src_label,
            "rating_distribution": dist,
            "top_genres": top_genres,
        }

    def get_user_ratings(self, user_id: int) -> dict:
        self._require_ready()
        recs = self._fetch_user_and_ratings(user_id)
        sorted_recs = sorted(recs, key=lambda r: (-r.rating, -r.timestamp, r.movie_id))
        items = []
        pos_count = 0
        for r in sorted_recs:
            movie = self._movies[r.movie_id]
            is_pos = r.rating >= POSITIVE_THRESHOLD
            if is_pos:
                pos_count += 1
            items.append(
                {
                    "movie_id": movie.movie_id,
                    "title": movie.title,
                    "raw_title": movie.raw_title,
                    "year": movie.year,
                    "genres": movie.genres,
                    "genres_id": movie.genres_id,
                    "rating": r.rating,
                    "is_positive": is_pos,
                    "timestamp": r.timestamp,
                    "metadata": self._metadata_dict(movie.movie_id),
                }
            )
        return {
            "user_id": user_id,
            "total_ratings": len(items),
            "positive_count": pos_count,
            "ratings": items,
        }

    def get_recommendations(self, user_id: int, limit: int) -> dict:
        artifacts, item_ids, popularity = self._require_ready()
        recs = self._fetch_user_and_ratings(user_id)
        single_user_map = {user_id: 0}
        X_u, seen_u = build_interaction_matrices(
            recs,
            user_id_to_idx=single_user_map,
            item_id_to_idx=self._item_id_to_idx,
            positive_threshold=POSITIVE_THRESHOLD,
        )
        pop_arr = popularity if popularity.sum() > 0 else fit_most_popular(artifacts.X)
        rec = recommend_for_user(
            user_id=user_id,
            user_id_to_idx=single_user_map,
            item_ids=item_ids,
            movies=self._movies,
            X=X_u,
            seen=seen_u,
            B=artifacts.B,
            popularity=pop_arr,
            limit=limit,
        )
        return {
            "user_id": rec.user_id,
            "source": rec.source,
            "source_label": rec.source_label,
            "limit_requested": rec.limit_requested,
            "returned_count": rec.returned_count,
            "available_candidates": rec.available_candidates,
            "seen_count": rec.seen_count,
            "positive_count": rec.positive_count,
            "notice": rec.notice,
            "items": [
                {
                    "rank": it.rank,
                    "movie_id": it.movie_id,
                    "title": it.title,
                    "raw_title": it.raw_title,
                    "year": it.year,
                    "genres": it.genres,
                    "genres_id": it.genres_id,
                    "score": it.score,
                    "popularity_count": it.popularity_count,
                    "source": it.source,
                    "metadata": self._metadata_dict(it.movie_id),
                }
                for it in rec.items
            ],
        }

    def get_explanation(self, user_id: int, movie_id: int) -> dict:
        artifacts, item_ids, popularity = self._require_ready()
        recs = self._fetch_user_and_ratings(user_id)
        single_user_map = {user_id: 0}
        X_u, _ = build_interaction_matrices(
            recs,
            user_id_to_idx=single_user_map,
            item_id_to_idx=self._item_id_to_idx,
            positive_threshold=POSITIVE_THRESHOLD,
        )
        expl = explain_recommendation(
            user_id=user_id,
            movie_id=movie_id,
            user_id_to_idx=single_user_map,
            item_id_to_idx=self._item_id_to_idx,
            item_ids=item_ids,
            movies=self._movies,
            X=X_u,
            B=artifacts.B,
            popularity=popularity,
            max_contributors=3,
        )
        return {
            "user_id": expl.user_id,
            "movie_id": expl.movie_id,
            "movie_title": expl.movie_title,
            "source": expl.source,
            "raw_score": expl.raw_score,
            "popularity_count": expl.popularity_count,
            "total_signed_contribution_sum": expl.total_signed_contribution_sum,
            "positive_contribution_sum": expl.positive_contribution_sum,
            "negative_contribution_sum": expl.negative_contribution_sum,
            "positive_contributor_count": expl.positive_contributor_count,
            "negative_contributor_count": expl.negative_contributor_count,
            "top_positive_contributors": [
                {
                    "movie_id": c.movie_id,
                    "title": c.title,
                    "raw_title": c.raw_title,
                    "year": c.year,
                    "genres": c.genres,
                    "genres_id": c.genres_id,
                    "contribution": c.contribution,
                }
                for c in expl.top_positive_contributors
            ],
            "summary_text": expl.summary_text,
        }

    def get_movie(self, movie_id: int) -> dict:
        _, _, popularity = self._require_ready()
        if movie_id not in self._movies:
            raise KeyError(f"ID film {movie_id} tidak ditemukan dalam katalog LAYAR.")
        movie = self._movies[movie_id]
        i_idx = self._item_id_to_idx[movie_id]
        return {
            "movie_id": movie.movie_id,
            "title": movie.title,
            "raw_title": movie.raw_title,
            "year": movie.year,
            "genres": movie.genres,
            "genres_id": movie.genres_id,
            "imdb_url": movie.imdb_url,
            "release_date": movie.release_date,
            "popularity_count": int(popularity[i_idx]),
            "merged_original_ids": movie.merged_original_ids,
            "metadata": self._metadata_dict(movie.movie_id),
        }


def build_supabase_store(artifacts_dir: Path | None = None) -> SupabaseDataStore:
    """Create and load a SupabaseDataStore using backend environment variables."""
    store = SupabaseDataStore(
        supabase_url=os.getenv("SUPABASE_URL", "").strip(),
        service_role_key=os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip(),
        artifacts_dir=artifacts_dir or Path(os.getenv("LAYAR_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))),
    )
    store.load()
    return store
