"""FastAPI application for LAYAR movie recommendation & evaluation API."""

from __future__ import annotations

import csv
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from apps.api.schemas import (
    EvaluationExperimentsResponse,
    EvaluationFoldsResponse,
    EvaluationSummaryResponse,
    ExplanationResponse,
    HealthResponse,
    MovieSummary,
    RecommendationsResponse,
    UserRatingsResponse,
    UserSummaryResponse,
)
from apps.api.store import LocalDataStore, build_default_store
from apps.api.supabase_store import SupabaseDataStore, build_supabase_store
from ml.config import ALLOWED_LIMITS, DEFAULT_LIMIT, DEFAULT_PROCESSED_DATA_DIR, DEFAULT_RESULTS_DIR

DataStoreType = LocalDataStore | SupabaseDataStore


def _parse_cors_origins() -> list[str]:
    raw = os.getenv(
        "LAYAR_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    artifacts_dir: Path | None = None,
    results_dir: Path | None = None,
    data_mode: str | None = None,
    metadata_cache_path: Path | None = None,
    store_override: DataStoreType | None = None,
) -> FastAPI:
    """Create configured LAYAR FastAPI app, loading verified artifacts once at startup."""

    def _init_store() -> DataStoreType:
        if store_override is not None:
            return store_override
        resolved_mode = (data_mode or os.getenv("LAYAR_DATA_MODE", "local")).strip().lower()
        if resolved_mode == "supabase":
            return build_supabase_store(artifacts_dir=artifacts_dir)
        if (
            artifacts_dir is not None
            or results_dir is not None
            or data_mode is not None
            or metadata_cache_path is not None
        ):
            default = build_default_store()
            store = LocalDataStore(
                data_mode=resolved_mode,
                artifacts_dir=artifacts_dir or default.artifacts_dir,
                results_dir=results_dir or default.results_dir,
                metadata_cache_path=(
                    metadata_cache_path
                    or Path(os.getenv("LAYAR_PROCESSED_DATA_DIR", str(DEFAULT_PROCESSED_DATA_DIR)))
                    / "tmdb_metadata.json"
                ),
            )
            store.load()
            return store
        return build_default_store()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = _init_store()
        yield

    app = FastAPI(
        title="LAYAR API",
        description="API rekomendasi film EASE dan evaluasi 5-fold MovieLens 100K untuk LAYAR.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    def _get_store() -> DataStoreType:
        if not hasattr(app.state, "store") or app.state.store is None:
            app.state.store = _init_store()
        return app.state.store

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        store = _get_store()
        art = store.artifacts
        return HealthResponse(
            status="ok" if art is not None else "degraded",
            data_mode=store.data_mode,
            artifacts_loaded=art is not None,
            evaluation_loaded=store.evaluation_summary is not None,
            model_version=art.manifest.get("schema_version") if art else None,
            n_users=int(art.manifest["dimensions"]["n_users"]) if art else None,
            n_movies=int(art.manifest["dimensions"]["n_items"]) if art else None,
            lambda_reg=float(art.manifest["config"]["lambda_reg"]) if art else None,
            error=store.artifact_error,
        )

    @app.get("/api/v1/users/{user_id}", response_model=UserSummaryResponse)
    def get_user(user_id: int) -> UserSummaryResponse:
        store = _get_store()
        try:
            return UserSummaryResponse(**store.get_user_summary(user_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/users/{user_id}/ratings", response_model=UserRatingsResponse)
    def get_user_ratings(user_id: int) -> UserRatingsResponse:
        store = _get_store()
        try:
            return UserRatingsResponse(**store.get_user_ratings(user_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        "/api/v1/users/{user_id}/recommendations",
        response_model=RecommendationsResponse,
    )
    def get_recommendations(
        user_id: int,
        limit: int = Query(default=DEFAULT_LIMIT, description="Jumlah rekomendasi: 5, 10, atau 20."),
    ) -> RecommendationsResponse:
        if limit not in ALLOWED_LIMITS:
            raise HTTPException(
                status_code=400,
                detail=f"Parameter limit harus salah satu dari {list(ALLOWED_LIMITS)}, bukan {limit}.",
            )
        store = _get_store()
        try:
            return RecommendationsResponse(**store.get_recommendations(user_id, limit=limit))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        "/api/v1/users/{user_id}/explain/{movie_id}",
        response_model=ExplanationResponse,
    )
    def get_explanation(user_id: int, movie_id: int) -> ExplanationResponse:
        store = _get_store()
        try:
            return ExplanationResponse(**store.get_explanation(user_id, movie_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/movies/{movie_id}", response_model=MovieSummary)
    def get_movie(movie_id: int) -> MovieSummary:
        store = _get_store()
        try:
            return MovieSummary(**store.get_movie(movie_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/evaluation", response_model=EvaluationSummaryResponse)
    def get_evaluation() -> EvaluationSummaryResponse:
        store = _get_store()
        if store.evaluation_summary is None:
            store.reload_evaluation()
        summary = store.evaluation_summary
        if summary is None:
            return EvaluationSummaryResponse(
                available=False,
                message=store.evaluation_error or "Evaluasi belum dijalankan.",
            )
        return EvaluationSummaryResponse(
            available=True,
            generated_at=summary.get("generated_at"),
            implementation_note=summary.get("implementation_note"),
            config=summary.get("config"),
            cleaning_stats=summary.get("dataset", {}).get("cleaning_stats"),
            total_evaluated_user_fold_pairs=summary.get("total_evaluated_user_fold_pairs"),
            ease_beats_most_popular_all_folds=summary.get("ease_beats_most_popular_all_folds"),
            models=summary.get("models"),
            deltas_ease_minus_most_popular=summary.get("deltas_ease_minus_most_popular"),
            history_buckets=summary.get("history_buckets", []),
            pdf_reproduction_status=summary.get("pdf_diagnostic", {}).get("reproduction_status"),
        )

    @app.get("/api/v1/evaluation/folds", response_model=EvaluationFoldsResponse)
    def get_evaluation_folds() -> EvaluationFoldsResponse:
        store = _get_store()
        if store.evaluation_summary is None:
            store.reload_evaluation()
        summary = store.evaluation_summary
        if summary is None:
            return EvaluationFoldsResponse(
                available=False,
                message=store.evaluation_error or "Evaluasi belum dijalankan.",
            )
        return EvaluationFoldsResponse(
            available=True,
            top_k=int(summary.get("config", {}).get("top_k", 10)),
            folds=summary.get("folds", []),
        )

    @app.get("/api/v1/evaluation/experiments", response_model=EvaluationExperimentsResponse)
    def get_evaluation_experiments() -> EvaluationExperimentsResponse:
        store = _get_store()
        art = store.artifacts
        active_model = {
            "data_mode": store.data_mode,
            "artifacts_loaded": art is not None,
            "lambda_reg": float(art.manifest["config"]["lambda_reg"]) if art else None,
            "positive_threshold": int(art.manifest["config"].get("positive_threshold", 4)) if art else None,
            "n_users": int(art.manifest["dimensions"]["n_users"]) if art else None,
            "n_movies": int(art.manifest["dimensions"]["n_items"]) if art else None,
        }

        base_results = getattr(store, "results_dir", DEFAULT_RESULTS_DIR)
        exp_root = Path(base_results) / "eksperimen"

        def _read_csv_rows(path: Path) -> list[dict]:
            if not path.is_file():
                return []
            with path.open("r", encoding="utf-8") as f:
                return list(csv.DictReader(f))

        def _read_json_file(path: Path) -> dict | None:
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))

        p2_dir = exp_root / "phase02"
        p2_summary = _read_csv_rows(p2_dir / "metrics_summary.csv")
        phase02_payload = (
            {
                "available": True,
                "config": _read_json_file(p2_dir / "experiment_config.json"),
                "fold_hash": _read_json_file(p2_dir / "fold_assignment_hash.json"),
                "validation": _read_json_file(p2_dir / "experiment_validation.json"),
                "summary": p2_summary,
            }
            if p2_summary
            else {"available": False, "message": "Hasil eksperimen Fase 02 (Multi-K) belum tersedia."}
        )

        p3_dir = exp_root / "phase03"
        p3_comp = _read_csv_rows(p3_dir / "comparison_summary.csv")
        phase03_payload = (
            {
                "available": True,
                "config": _read_json_file(p3_dir / "experiment_config.json"),
                "validation": _read_json_file(p3_dir / "experiment_validation.json"),
                "parameter_stability": _read_json_file(p3_dir / "parameter_stability.json"),
                "selected_parameters": _read_csv_rows(p3_dir / "selected_parameters.csv"),
                "comparison_summary": p3_comp,
                "threshold_sensitivity": _read_csv_rows(p3_dir / "threshold_sensitivity.csv"),
                "threshold_common_users": _read_csv_rows(p3_dir / "threshold_common_users.csv"),
            }
            if p3_comp
            else {"available": False, "message": "Hasil eksperimen Fase 03 (Nested CV & Sensitivitas) belum tersedia."}
        )

        p4_sel = _read_json_file(exp_root / "phase04" / "final_model_selection.json")
        any_available = bool(p2_summary or p3_comp or p4_sel)
        return EvaluationExperimentsResponse(
            available=any_available,
            message=None if any_available else "Data eksperimen tambahan belum tersedia di hasil/eksperimen/.",
            active_model=active_model,
            phase02=phase02_payload,
            phase03=phase03_payload,
            final_model_selection=p4_sel,
        )

    return app


app = create_app()
