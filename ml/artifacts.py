"""Safe artifact serialization, manifest verification, and read-only runtime store.

Never uses pickle (allow_pickle=False enforced strictly).
Validates file hashes, ID ordering hashes, dimensions, schema version, and diag(B) == 0.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.config import (
    ARTIFACT_SCHEMA_VERSION,
    LAMBDA_REG,
    POSITIVE_THRESHOLD,
)
from ml.data import CleanDataset, MovieRecord, RatingRecord, compute_file_sha256


class ArtifactValidationError(RuntimeError):
    """Raised when saved model artifacts are missing, corrupted, or mutually inconsistent."""


@dataclass
class LoadedArtifacts:
    """Validated in-memory artifacts loaded once at API startup or CLI runtime."""

    manifest: dict
    B: np.ndarray
    X: np.ndarray
    seen: np.ndarray
    popularity: np.ndarray
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_id_to_idx: dict[int, int]
    item_id_to_idx: dict[int, int]
    movies: dict[int, MovieRecord]
    genre_names: list[str]
    ratings_by_user: dict[int, list[RatingRecord]]
    cleaning_stats: dict


def hash_int_array(arr: np.ndarray) -> str:
    """Compute deterministic SHA-256 hash of a 1D int64 ID sequence."""
    contiguous = np.ascontiguousarray(arr, dtype=np.int64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def save_artifacts(
    dataset: CleanDataset,
    B: np.ndarray,
    popularity: np.ndarray,
    artifacts_dir: Path,
    lambda_reg: float = LAMBDA_REG,
) -> Path:
    """Save EASE model arrays, movie catalog, ratings index, and integrity manifest."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Sanity checks before persisting
    n_users, n_items = dataset.X.shape
    if B.shape != (n_items, n_items):
        raise ArtifactValidationError(
            f"B shape {B.shape} does not match expected {(n_items, n_items)}."
        )
    if dataset.seen.shape != (n_users, n_items):
        raise ArtifactValidationError(
            f"seen shape {dataset.seen.shape} does not match expected {(n_users, n_items)}."
        )
    if popularity.shape != (n_items,):
        raise ArtifactValidationError(
            f"popularity shape {popularity.shape} does not match expected {(n_items,)}."
        )
    if not np.allclose(np.diag(B), 0.0, atol=1e-12):
        raise ArtifactValidationError("Matrix B diagonal is not zero.")

    rating_user_ids = np.array([r.user_id for r in dataset.ratings], dtype=np.int64)
    rating_movie_ids = np.array([r.movie_id for r in dataset.ratings], dtype=np.int64)
    rating_values = np.array([r.rating for r in dataset.ratings], dtype=np.int8)
    rating_timestamps = np.array([r.timestamp for r in dataset.ratings], dtype=np.int64)
    rating_orig_ids = np.array([r.original_item_id for r in dataset.ratings], dtype=np.int64)

    arrays_path = artifacts_dir / "model_arrays.npz"
    np.savez(
        arrays_path,
        B=np.asarray(B, dtype=np.float64),
        X=np.asarray(dataset.X, dtype=np.float64),
        seen=np.asarray(dataset.seen, dtype=bool),
        popularity=np.asarray(popularity, dtype=np.int64),
        user_ids=np.asarray(dataset.user_ids, dtype=np.int64),
        item_ids=np.asarray(dataset.item_ids, dtype=np.int64),
        rating_user_ids=rating_user_ids,
        rating_movie_ids=rating_movie_ids,
        rating_values=rating_values,
        rating_timestamps=rating_timestamps,
        rating_orig_ids=rating_orig_ids,
    )

    catalog_path = artifacts_dir / "movies_catalog.json"
    catalog_payload = {
        "genre_names": dataset.genre_names,
        "cleaning_stats": asdict(dataset.stats),
        "movies": [asdict(dataset.movies[int(mid)]) for mid in dataset.item_ids],
    }
    catalog_path.write_text(
        json.dumps(catalog_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "input_hashes": dataset.input_hashes,
        "artifact_hashes": {
            "model_arrays.npz": compute_file_sha256(arrays_path),
            "movies_catalog.json": compute_file_sha256(catalog_path),
        },
        "id_order_hashes": {
            "user_ids": hash_int_array(dataset.user_ids),
            "item_ids": hash_int_array(dataset.item_ids),
        },
        "config": {
            "lambda_reg": float(lambda_reg),
            "positive_threshold": POSITIVE_THRESHOLD,
            "canonical_movie_id_rule": "min(original_item_id)",
            "dedup_rating_rule": "latest timestamp, tie-break smallest original_item_id",
            "score_dtype": "float64",
        },
        "dependencies": {
            "python_version": platform.python_version(),
            "python_executable_version": sys.version.split()[0],
            "numpy_version": np.__version__,
        },
        "dimensions": {
            "n_users": int(n_users),
            "n_items": int(n_items),
            "n_clean_ratings": len(dataset.ratings),
            "n_positive_ratings": int(dataset.stats.positive_ratings),
            "B_shape": list(B.shape),
            "X_shape": list(dataset.X.shape),
            "seen_shape": list(dataset.seen.shape),
            "popularity_shape": list(popularity.shape),
        },
    }

    manifest_path = artifacts_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_path


def load_artifacts(artifacts_dir: Path) -> LoadedArtifacts:
    """Load and strictly verify saved artifacts against manifest.json (allow_pickle=False)."""
    manifest_path = artifacts_dir / "manifest.json"
    arrays_path = artifacts_dir / "model_arrays.npz"
    catalog_path = artifacts_dir / "movies_catalog.json"

    for required_path in (manifest_path, arrays_path, catalog_path):
        if not required_path.exists():
            raise ArtifactValidationError(
                f"Artefak model tidak ditemukan: {required_path}. "
                f"Jalankan `uv run python -m ml.train` untuk membangun artefak lokal."
            )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactValidationError(f"manifest.json rusak: {exc}") from exc

    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactValidationError(
            f"Versi skema manifest tidak cocok: diharapkan {ARTIFACT_SCHEMA_VERSION}, "
            f"ditemukan {manifest.get('schema_version')!r}."
        )

    expected_hashes = manifest.get("artifact_hashes", {})
    for filename, path in (("model_arrays.npz", arrays_path), ("movies_catalog.json", catalog_path)):
        actual_hash = compute_file_sha256(path)
        expected_hash = expected_hashes.get(filename)
        if not expected_hash or actual_hash != expected_hash:
            raise ArtifactValidationError(
                f"Hash berkas artefak '{filename}' tidak cocok dengan manifest "
                f"(diharapkan {expected_hash}, aktual {actual_hash})."
            )

    try:
        with np.load(arrays_path, allow_pickle=False) as data:
            required_arrays = (
                "B",
                "X",
                "seen",
                "popularity",
                "user_ids",
                "item_ids",
                "rating_user_ids",
                "rating_movie_ids",
                "rating_values",
                "rating_timestamps",
                "rating_orig_ids",
            )
            for key in required_arrays:
                if key not in data:
                    raise ArtifactValidationError(f"Array '{key}' tidak ada di model_arrays.npz.")
            B = np.array(data["B"], dtype=np.float64)
            X = np.array(data["X"], dtype=np.float64)
            seen = np.array(data["seen"], dtype=bool)
            popularity = np.array(data["popularity"], dtype=np.int64)
            user_ids = np.array(data["user_ids"], dtype=np.int64)
            item_ids = np.array(data["item_ids"], dtype=np.int64)
            rating_user_ids = np.array(data["rating_user_ids"], dtype=np.int64)
            rating_movie_ids = np.array(data["rating_movie_ids"], dtype=np.int64)
            rating_values = np.array(data["rating_values"], dtype=np.int8)
            rating_timestamps = np.array(data["rating_timestamps"], dtype=np.int64)
            rating_orig_ids = np.array(data["rating_orig_ids"], dtype=np.int64)
    except ArtifactValidationError:
        raise
    except Exception as exc:
        raise ArtifactValidationError(f"Gagal memuat model_arrays.npz secara aman: {exc}") from exc

    dims = manifest.get("dimensions", {})
    n_users = int(dims.get("n_users", -1))
    n_items = int(dims.get("n_items", -1))
    n_ratings = int(dims.get("n_clean_ratings", -1))

    if B.shape != (n_items, n_items):
        raise ArtifactValidationError(f"Dimensi B {B.shape} tidak cocok dengan manifest ({n_items}, {n_items}).")
    if X.shape != (n_users, n_items):
        raise ArtifactValidationError(f"Dimensi X {X.shape} tidak cocok dengan manifest ({n_users}, {n_items}).")
    if seen.shape != (n_users, n_items):
        raise ArtifactValidationError(f"Dimensi seen {seen.shape} tidak cocok dengan manifest ({n_users}, {n_items}).")
    if popularity.shape != (n_items,):
        raise ArtifactValidationError(f"Dimensi popularity {popularity.shape} tidak cocok dengan manifest ({n_items},).")
    if user_ids.shape != (n_users,) or item_ids.shape != (n_items,):
        raise ArtifactValidationError("Dimensi user_ids atau item_ids tidak cocok dengan manifest.")
    if rating_user_ids.shape != (n_ratings,):
        raise ArtifactValidationError("Jumlah rating tersimpan tidak cocok dengan manifest.")

    id_hashes = manifest.get("id_order_hashes", {})
    if hash_int_array(user_ids) != id_hashes.get("user_ids"):
        raise ArtifactValidationError("Hash urutan user_ids tidak cocok dengan manifest.")
    if hash_int_array(item_ids) != id_hashes.get("item_ids"):
        raise ArtifactValidationError("Hash urutan item_ids tidak cocok dengan manifest.")

    if not np.allclose(np.diag(B), 0.0, atol=1e-12):
        raise ArtifactValidationError("Diagonal matriks B tidak bernilai nol.")

    catalog_payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    movies_list = catalog_payload.get("movies", [])
    if len(movies_list) != n_items:
        raise ArtifactValidationError(
            f"Jumlah film di movies_catalog.json ({len(movies_list)}) != n_items ({n_items})."
        )

    movies: dict[int, MovieRecord] = {}
    catalog_ids: list[int] = []
    for raw_m in movies_list:
        rec = MovieRecord(
            movie_id=int(raw_m["movie_id"]),
            title=str(raw_m["title"]),
            raw_title=str(raw_m["raw_title"]),
            year=int(raw_m["year"]) if raw_m["year"] is not None else None,
            release_date=str(raw_m.get("release_date", "")),
            imdb_url=str(raw_m.get("imdb_url", "")),
            genres=list(raw_m.get("genres", [])),
            genres_id=list(raw_m.get("genres_id", [])),
            merged_original_ids=[int(x) for x in raw_m.get("merged_original_ids", [])],
        )
        movies[rec.movie_id] = rec
        catalog_ids.append(rec.movie_id)

    if not np.array_equal(np.array(catalog_ids, dtype=np.int64), item_ids):
        raise ArtifactValidationError("Urutan movie_id pada movies_catalog.json tidak cocok dengan item_ids.")

    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
    item_id_to_idx = {int(iid): idx for idx, iid in enumerate(item_ids)}

    ratings_by_user: dict[int, list[RatingRecord]] = {int(uid): [] for uid in user_ids}
    for u, m, val, ts, orig in zip(
        rating_user_ids.tolist(),
        rating_movie_ids.tolist(),
        rating_values.tolist(),
        rating_timestamps.tolist(),
        rating_orig_ids.tolist(),
    ):
        ratings_by_user[u].append(
            RatingRecord(
                user_id=u,
                movie_id=m,
                rating=int(val),
                timestamp=ts,
                original_item_id=orig,
            )
        )

    return LoadedArtifacts(
        manifest=manifest,
        B=B,
        X=X,
        seen=seen,
        popularity=popularity,
        user_ids=user_ids,
        item_ids=item_ids,
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
        movies=movies,
        genre_names=list(catalog_payload.get("genre_names", [])),
        ratings_by_user=ratings_by_user,
        cleaning_stats=dict(catalog_payload.get("cleaning_stats", {})),
    )
