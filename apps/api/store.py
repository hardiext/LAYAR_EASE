"""Local artifact & evaluation store adapter for LAYAR API.

Loads verified artifacts once at startup without retraining per request.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ml.artifacts import ArtifactValidationError, LoadedArtifacts, load_artifacts
from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    POSITIVE_THRESHOLD,
)
from ml.model import explain_recommendation, recommend_for_user
from ml.tmdb import MovieMetadataRecord, load_metadata_cache


@dataclass
class LocalDataStore:
    """In-memory read-only store backed by verified local artifacts and evaluation outputs."""

    data_mode: str
    artifacts_dir: Path
    results_dir: Path
    metadata_cache_path: Path = DEFAULT_PROCESSED_DATA_DIR / "tmdb_metadata.json"
    artifacts: LoadedArtifacts | None = None
    artifact_error: str | None = None
    evaluation_summary: dict | None = None
    evaluation_error: str | None = None
    metadata_by_movie: dict[int, MovieMetadataRecord] = field(default_factory=dict)

    def load(self) -> None:
        """Load model artifacts, optional TMDB metadata cache, and evaluation summary from local filesystem."""
        if self.data_mode != "local":
            self.artifacts = None
            self.artifact_error = (
                f"LAYAR_DATA_MODE='{self.data_mode}' tidak dikenali. Gunakan 'local' atau 'supabase'."
            )
            return

        try:
            self.artifacts = load_artifacts(self.artifacts_dir)
            self.artifact_error = None
        except ArtifactValidationError as exc:
            self.artifacts = None
            self.artifact_error = str(exc)

        try:
            self.metadata_by_movie = load_metadata_cache(self.metadata_cache_path)
        except (OSError, json.JSONDecodeError, ValueError):
            self.metadata_by_movie = {}

        self.reload_evaluation()

    def _metadata_dict(self, movie_id: int) -> dict | None:
        rec = self.metadata_by_movie.get(movie_id)
        return rec.to_api_dict() if rec is not None else None

    def reload_evaluation(self) -> None:
        """Load hasil/ringkasan.json if available; otherwise mark evaluation as not yet run."""
        summary_path = self.results_dir / "ringkasan.json"
        if not summary_path.exists():
            self.evaluation_summary = None
            self.evaluation_error = (
                "Evaluasi belum dijalankan. Jalankan `uv run python -m ml.evaluate` "
                "untuk menghasilkan hasil/ringkasan.json."
            )
            return

        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if "models" not in data or "folds" not in data:
                raise ValueError("Struktur ringkasan.json tidak lengkap.")
            self.evaluation_summary = data
            self.evaluation_error = None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.evaluation_summary = None
            self.evaluation_error = f"Gagal membaca hasil evaluasi: {exc}"

    def require_artifacts(self) -> LoadedArtifacts:
        """Return loaded artifacts or raise RuntimeError with honest recovery guidance."""
        if self.artifacts is None:
            raise RuntimeError(
                self.artifact_error
                or "Artefak model belum dimuat. Jalankan `uv run python -m ml.train`."
            )
        return self.artifacts

    def get_user_summary(self, user_id: int) -> dict:
        artifacts = self.require_artifacts()
        if user_id not in artifacts.user_id_to_idx:
            raise KeyError(f"ID pengguna {user_id} tidak ditemukan dalam dataset MovieLens 100K.")

        u_idx = artifacts.user_id_to_idx[user_id]
        ratings = artifacts.ratings_by_user.get(user_id, [])
        rated_count = int(artifacts.seen[u_idx].sum())
        positive_count = int((artifacts.X[u_idx] > 0.0).sum())
        non_positive_count = rated_count - positive_count
        available_candidates = int((~artifacts.seen[u_idx]).sum())

        dist = {str(r): 0 for r in range(1, 6)}
        genre_counter: Counter[str] = Counter()
        for rec in ratings:
            dist[str(rec.rating)] = dist.get(str(rec.rating), 0) + 1
            if rec.rating >= POSITIVE_THRESHOLD:
                movie = artifacts.movies[rec.movie_id]
                for g in movie.genres_id:
                    genre_counter[g] += 1

        top_genres = [
            {"genre": g, "count": int(cnt)}
            for g, cnt in genre_counter.most_common(5)
        ]

        if positive_count > 0:
            src, src_label = "ease", "EASE"
        else:
            src, src_label = "most_popular", "Berdasarkan popularitas"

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
        artifacts = self.require_artifacts()
        if user_id not in artifacts.user_id_to_idx:
            raise KeyError(f"ID pengguna {user_id} tidak ditemukan dalam dataset MovieLens 100K.")

        recs = artifacts.ratings_by_user.get(user_id, [])
        sorted_recs = sorted(recs, key=lambda r: (-r.rating, -r.timestamp, r.movie_id))
        items = []
        pos_count = 0
        for r in sorted_recs:
            movie = artifacts.movies[r.movie_id]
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
        artifacts = self.require_artifacts()
        rec = recommend_for_user(
            user_id=user_id,
            user_id_to_idx=artifacts.user_id_to_idx,
            item_ids=artifacts.item_ids,
            movies=artifacts.movies,
            X=artifacts.X,
            seen=artifacts.seen,
            B=artifacts.B,
            popularity=artifacts.popularity,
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
        artifacts = self.require_artifacts()
        expl = explain_recommendation(
            user_id=user_id,
            movie_id=movie_id,
            user_id_to_idx=artifacts.user_id_to_idx,
            item_id_to_idx=artifacts.item_id_to_idx,
            item_ids=artifacts.item_ids,
            movies=artifacts.movies,
            X=artifacts.X,
            B=artifacts.B,
            popularity=artifacts.popularity,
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
        artifacts = self.require_artifacts()
        if movie_id not in artifacts.movies:
            raise KeyError(f"ID film {movie_id} tidak ditemukan dalam katalog LAYAR.")
        movie = artifacts.movies[movie_id]
        i_idx = artifacts.item_id_to_idx[movie_id]
        return {
            "movie_id": movie.movie_id,
            "title": movie.title,
            "raw_title": movie.raw_title,
            "year": movie.year,
            "genres": movie.genres,
            "genres_id": movie.genres_id,
            "imdb_url": movie.imdb_url,
            "release_date": movie.release_date,
            "popularity_count": int(artifacts.popularity[i_idx]),
            "merged_original_ids": movie.merged_original_ids,
            "metadata": self._metadata_dict(movie.movie_id),
        }


def build_default_store() -> LocalDataStore:
    """Create local store from environment variables."""
    data_mode = os.getenv("LAYAR_DATA_MODE", "local").strip().lower()
    artifacts_dir = Path(os.getenv("LAYAR_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    results_dir = Path(os.getenv("LAYAR_RESULTS_DIR", str(DEFAULT_RESULTS_DIR)))
    processed_dir = Path(os.getenv("LAYAR_PROCESSED_DATA_DIR", str(DEFAULT_PROCESSED_DATA_DIR)))
    store = LocalDataStore(
        data_mode=data_mode,
        artifacts_dir=artifacts_dir,
        results_dir=results_dir,
        metadata_cache_path=processed_dir / "tmdb_metadata.json",
    )
    store.load()
    return store
