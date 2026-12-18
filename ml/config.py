"""Central configuration and constants for LAYAR ML pipeline."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_local_env(root: Path = PROJECT_ROOT) -> None:
    """Load key=value pairs from .env and .env.local without overriding existing OS env vars."""
    for filename in (".env", ".env.local"):
        env_path = root / filename
        if not env_path.is_file():
            continue
        try:
            content = env_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


load_local_env()

DEFAULT_RAW_DATA_DIR = Path(
    os.getenv("LAYAR_RAW_DATA_DIR", str(PROJECT_ROOT / "data" / "raw" / "ml-100k"))
)
DEFAULT_PROCESSED_DATA_DIR = Path(
    os.getenv("LAYAR_PROCESSED_DATA_DIR", str(PROJECT_ROOT / "data" / "processed"))
)
DEFAULT_ARTIFACTS_DIR = Path(
    os.getenv("LAYAR_ARTIFACTS_DIR", str(PROJECT_ROOT / "ml" / "artifacts"))
)
DEFAULT_RESULTS_DIR = Path(
    os.getenv("LAYAR_RESULTS_DIR", str(PROJECT_ROOT / "hasil"))
)

MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

LAMBDA_REG: float = 100.0
POSITIVE_THRESHOLD: int = 4
EVAL_SEED: int = 42
NUM_FOLDS: int = 5
EVAL_TOP_K: int = 10
ALLOWED_LIMITS: tuple[int, ...] = (5, 10, 20)
DEFAULT_LIMIT: int = 10
ARTIFACT_SCHEMA_VERSION: str = "1.0.0"

# Indonesian display labels for MovieLens 100K genre names (original names preserved too)
GENRE_LABELS_ID: dict[str, str] = {
    "unknown": "Lainnya",
    "Action": "Aksi",
    "Adventure": "Petualangan",
    "Animation": "Animasi",
    "Children's": "Anak",
    "Comedy": "Komedi",
    "Crime": "Kriminal",
    "Documentary": "Dokumenter",
    "Drama": "Drama",
    "Fantasy": "Fantasi",
    "Film-Noir": "Film-Noir",
    "Horror": "Horor",
    "Musical": "Musikal",
    "Mystery": "Misteri",
    "Romance": "Romansa",
    "Sci-Fi": "Fiksi Ilmiah",
    "Thriller": "Thriller",
    "War": "Perang",
    "Western": "Western",
}

# PDF report reference figures — strictly for post-hoc diagnostic comparison only!
# NEVER use these values as algorithm inputs or UI actual results.
PDF_REFERENCE_DATA_STATS: dict[str, int] = {
    "raw_ratings": 100_000,
    "raw_users": 943,
    "raw_items": 1_682,
    "after_unknown_removed_ratings": 99_991,
    "clean_ratings": 99_684,
    "clean_items": 1_663,
    "positive_ratings": 55_198,
    "rating_1": 6_083,
    "rating_2": 11_337,
    "rating_3": 27_066,
    "rating_4": 34_058,
    "rating_5": 21_140,
}

PDF_REFERENCE_FOLD_COUNTS: list[dict[str, int]] = [
    {"fold": 1, "train_ratings": 79_747, "test_ratings": 19_937, "test_positives": 11_029, "evaluated_users": 942},
    {"fold": 2, "train_ratings": 79_747, "test_ratings": 19_937, "test_positives": 11_043, "evaluated_users": 942},
    {"fold": 3, "train_ratings": 79_747, "test_ratings": 19_937, "test_positives": 11_043, "evaluated_users": 940},
    {"fold": 4, "train_ratings": 79_747, "test_ratings": 19_937, "test_positives": 11_051, "evaluated_users": 939},
    {"fold": 5, "train_ratings": 79_748, "test_ratings": 19_936, "test_positives": 11_032, "evaluated_users": 941},
]

PDF_REFERENCE_METRICS: dict[str, dict[str, float]] = {
    "ease": {
        "precision_at_10": 0.2572,
        "recall_at_10": 0.2840,
        "ndcg_at_10": 0.3644,
        "hit_rate_at_10": 0.8627,
        "precision_std": 0.0031,
        "recall_std": 0.0061,
        "ndcg_std": 0.0035,
        "hit_rate_std": 0.0104,
    },
    "most_popular": {
        "precision_at_10": 0.1344,
        "recall_at_10": 0.1253,
        "ndcg_at_10": 0.1759,
        "hit_rate_at_10": 0.6288,
    },
}
