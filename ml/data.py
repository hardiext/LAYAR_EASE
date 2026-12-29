"""MovieLens 100K ingestion, cleaning, deterministic deduplication, and matrix construction."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import ssl
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ml.config import (
    GENRE_LABELS_ID,
    MOVIELENS_100K_URL,
    POSITIVE_THRESHOLD,
)

YEAR_PATTERN = re.compile(r"\((\d{4})\)")
TRAILING_ARTICLE_PATTERN = re.compile(r"^(.*),\s+(The|A|An)$")


@dataclass(frozen=True)
class MovieRecord:
    """Canonical movie record after removing 'unknown' and merging identical (title, year)."""

    movie_id: int
    title: str
    raw_title: str
    year: int | None
    release_date: str
    imdb_url: str
    genres: list[str]
    genres_id: list[str]
    merged_original_ids: list[int]


@dataclass(frozen=True)
class RatingRecord:
    """Cleaned rating record mapped to canonical movie_id."""

    user_id: int
    movie_id: int
    rating: int
    timestamp: int
    original_item_id: int


@dataclass(frozen=True)
class CleaningStats:
    """Stage-by-stage cleaning audit statistics."""

    raw_ratings: int
    raw_users: int
    raw_items: int
    unknown_item_ids: list[int]
    unknown_ratings_removed: int
    after_unknown_removed_ratings: int
    duplicate_movie_groups: int
    duplicate_ratings_removed: int
    clean_ratings: int
    clean_users: int
    clean_items: int
    positive_ratings: int
    non_positive_ratings: int
    rating_distribution: dict[str, int]
    sparsity: float


@dataclass
class CleanDataset:
    """Full cleaned dataset ready for modeling, evaluation, and serialization."""

    movies: dict[int, MovieRecord]
    ratings: list[RatingRecord]
    original_to_canonical_id: dict[int, int]
    genre_names: list[str]
    stats: CleaningStats
    input_hashes: dict[str, str]
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_id_to_idx: dict[int, int]
    item_id_to_idx: dict[int, int]
    X: np.ndarray
    seen: np.ndarray


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_movielens_100k(target_raw_dir: Path, url: str = MOVIELENS_100K_URL) -> dict[str, str]:
    """Download and safely extract MovieLens 100K zip if required files are missing.

    Never fabricates a checksum; computes and returns the observed SHA-256 of the downloaded archive
    and extracted files. Protects against zip-slip path traversal.
    """
    required = ("u.data", "u.item", "u.genre")
    if all((target_raw_dir / name).exists() for name in required):
        return {name: compute_file_sha256(target_raw_dir / name) for name in required}

    target_raw_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = target_raw_dir.parent / "ml-100k.zip"
    ssl_context: ssl.SSLContext | None = None
    if url.lower().startswith("https://"):
        try:
            import certifi

            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_context = ssl.create_default_context()
    with urllib.request.urlopen(url, context=ssl_context, timeout=60) as resp, zip_path.open(
        "wb"
    ) as dst:
        shutil.copyfileobj(resp, dst)
    archive_sha256 = compute_file_sha256(zip_path)

    extract_root = target_raw_dir.parent.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (extract_root / member.filename).resolve()
            if not str(member_path).startswith(str(extract_root)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(extract_root)

    if not all((target_raw_dir / name).exists() for name in required):
        raise FileNotFoundError(
            f"Dataset files {required} not found in {target_raw_dir} after extraction."
        )

    hashes = {"archive_zip": archive_sha256}
    for name in required:
        hashes[name] = compute_file_sha256(target_raw_dir / name)
    return hashes


def parse_genres(u_genre_path: Path) -> list[str]:
    """Parse u.genre (`name|index`) into an ordered list of genre names."""
    indexed: list[tuple[int, str]] = []
    with u_genre_path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            name, idx_str = parts[0].strip(), parts[1].strip()
            indexed.append((int(idx_str), name))
    indexed.sort(key=lambda pair: pair[0])
    return [name for _, name in indexed]


def extract_title_and_year(raw_title: str, release_date: str = "") -> tuple[str, str, int | None]:
    """Extract canonical comparison base title, clean display title, and release year.

    Returns:
        (dedup_base_title, display_title, year)
    """
    cleaned = raw_title.strip()
    matches = list(YEAR_PATTERN.finditer(cleaned))
    year: int | None = None
    base_title = cleaned

    if matches:
        last_match = matches[-1]
        year = int(last_match.group(1))
        # Remove the matched `(YYYY)` segment from the title for base/display title
        before = cleaned[: last_match.start()].rstrip()
        after = cleaned[last_match.end() :].lstrip()
        base_title = f"{before} {after}".strip() if after else before
    elif release_date:
        date_parts = release_date.strip().split("-")
        if date_parts and date_parts[-1].isdigit() and len(date_parts[-1]) == 4:
            year = int(date_parts[-1])

    display_title = format_display_title(base_title)
    return base_title, display_title, year


def format_display_title(base_title: str) -> str:
    """Format trailing MovieLens article (e.g. 'Rock, The' -> 'The Rock') for clean UI display."""
    match = TRAILING_ARTICLE_PATTERN.match(base_title)
    if match:
        main_part, article = match.group(1).strip(), match.group(2)
        return f"{article} {main_part}"
    return base_title


def parse_raw_items(
    u_item_path: Path, genre_names: list[str]
) -> list[dict]:
    """Parse u.item (`|`-delimited, Latin-1) into raw item dictionaries."""
    raw_items: list[dict] = []
    with u_item_path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 5 + len(genre_names):
                raise ValueError(
                    f"Malformed u.item row (expected >= {5 + len(genre_names)} fields, got {len(parts)}): {line[:80]}"
                )
            item_id = int(parts[0])
            raw_title = parts[1].strip()
            release_date = parts[2].strip()
            imdb_url = parts[4].strip()
            flags = [int(v) for v in parts[5 : 5 + len(genre_names)]]
            item_genres = [
                genre_names[idx]
                for idx, flag in enumerate(flags)
                if flag == 1 and genre_names[idx].lower() != "unknown"
            ]
            raw_items.append(
                {
                    "item_id": item_id,
                    "raw_title": raw_title,
                    "release_date": release_date,
                    "imdb_url": imdb_url,
                    "genres": item_genres,
                }
            )
    return raw_items


def parse_raw_ratings(u_data_path: Path) -> list[tuple[int, int, int, int]]:
    """Parse u.data (TSV without header: user_id, item_id, rating, timestamp)."""
    ratings: list[tuple[int, int, int, int]] = []
    with u_data_path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 4:
                raise ValueError(f"Malformed u.data row: {line!r}")
            ratings.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
    return ratings


def clean_and_deduplicate(
    raw_items: list[dict],
    raw_ratings: list[tuple[int, int, int, int]],
    genre_names: list[str],
    input_hashes: dict[str, str] | None = None,
) -> CleanDataset:
    """Clean MovieLens items & ratings deterministically and build X and Seen matrices.

    Rules:
    1. Exclude any movie whose title is 'unknown' (case-insensitive).
    2. Merge movies with identical deterministic (base_title, year) key (no fuzzy matching).
       Canonical ID = smallest original item_id in the group.
       Genres are merged in canonical genre order while preserving the canonical item's title/url.
    3. For duplicate ratings by the same user on the same canonical movie:
       keep the latest timestamp; if timestamps tie, keep the smallest original item_id.
    4. Build X (float64: 1.0 for rating >= 4, 0.0 otherwise) and Seen (bool: True for all ratings 1-5).
    """
    raw_ratings_count = len(raw_ratings)
    raw_users_set = {u for u, _, _, _ in raw_ratings}
    raw_items_count = len(raw_items)

    unknown_ids: set[int] = set()
    groups: dict[tuple[str, int | None], list[dict]] = {}

    for item in sorted(raw_items, key=lambda x: x["item_id"]):
        if item["raw_title"].strip().lower() == "unknown":
            unknown_ids.add(item["item_id"])
            continue
        base_title, display_title, year = extract_title_and_year(
            item["raw_title"], item.get("release_date", "")
        )
        dedup_key = (base_title.strip().casefold(), year)
        enriched = {
            **item,
            "base_title": base_title,
            "display_title": display_title,
            "year": year,
        }
        groups.setdefault(dedup_key, []).append(enriched)

    movies: dict[int, MovieRecord] = {}
    original_to_canonical_id: dict[int, int] = {}
    duplicate_movie_groups = 0

    genre_order = {name: i for i, name in enumerate(genre_names)}

    for group_items in groups.values():
        group_items.sort(key=lambda x: x["item_id"])
        canonical = group_items[0]
        canonical_id = canonical["item_id"]
        if len(group_items) > 1:
            duplicate_movie_groups += 1

        merged_ids = [it["item_id"] for it in group_items]
        for orig_id in merged_ids:
            original_to_canonical_id[orig_id] = canonical_id

        # Preserve canonical item's genres, unioning any genre present on merged duplicates cleanly
        merged_genres_set: set[str] = set()
        for it in group_items:
            merged_genres_set.update(it["genres"])
        merged_genres = sorted(
            merged_genres_set,
            key=lambda g: (genre_order.get(g, 999), g),
        )
        merged_genres_id = [GENRE_LABELS_ID.get(g, g) for g in merged_genres]

        movies[canonical_id] = MovieRecord(
            movie_id=canonical_id,
            title=canonical["display_title"],
            raw_title=canonical["raw_title"],
            year=canonical["year"],
            release_date=canonical["release_date"],
            imdb_url=canonical["imdb_url"],
            genres=merged_genres,
            genres_id=merged_genres_id,
            merged_original_ids=merged_ids,
        )

    # Filter unknown ratings & deduplicate user-movie ratings deterministically
    unknown_ratings_removed = 0
    best_ratings: dict[tuple[int, int], RatingRecord] = {}

    for user_id, orig_item_id, rating, timestamp in raw_ratings:
        if orig_item_id in unknown_ids or orig_item_id not in original_to_canonical_id:
            unknown_ratings_removed += 1
            continue
        canonical_id = original_to_canonical_id[orig_item_id]
        key = (user_id, canonical_id)
        candidate = RatingRecord(
            user_id=user_id,
            movie_id=canonical_id,
            rating=rating,
            timestamp=timestamp,
            original_item_id=orig_item_id,
        )
        existing = best_ratings.get(key)
        if existing is None:
            best_ratings[key] = candidate
        else:
            # Keep latest timestamp; if tie in timestamp, keep smallest original item_id
            if (candidate.timestamp > existing.timestamp) or (
                candidate.timestamp == existing.timestamp
                and candidate.original_item_id < existing.original_item_id
            ):
                best_ratings[key] = candidate

    after_unknown = raw_ratings_count - unknown_ratings_removed
    clean_ratings = sorted(best_ratings.values(), key=lambda r: (r.user_id, r.movie_id))
    duplicate_ratings_removed = after_unknown - len(clean_ratings)

    user_ids = np.array(sorted({r.user_id for r in clean_ratings}), dtype=np.int64)
    item_ids = np.array(sorted(movies.keys()), dtype=np.int64)
    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
    item_id_to_idx = {int(iid): idx for idx, iid in enumerate(item_ids)}

    X, seen = build_interaction_matrices(
        clean_ratings,
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
    )

    rating_dist = {str(r): 0 for r in range(1, 6)}
    for rec in clean_ratings:
        rating_dist[str(rec.rating)] = rating_dist.get(str(rec.rating), 0) + 1

    positive_ratings = sum(1 for r in clean_ratings if r.rating >= POSITIVE_THRESHOLD)
    non_positive_ratings = len(clean_ratings) - positive_ratings
    total_cells = len(user_ids) * len(item_ids)
    sparsity = 1.0 - (len(clean_ratings) / total_cells) if total_cells > 0 else 1.0

    stats = CleaningStats(
        raw_ratings=raw_ratings_count,
        raw_users=len(raw_users_set),
        raw_items=raw_items_count,
        unknown_item_ids=sorted(unknown_ids),
        unknown_ratings_removed=unknown_ratings_removed,
        after_unknown_removed_ratings=after_unknown,
        duplicate_movie_groups=duplicate_movie_groups,
        duplicate_ratings_removed=duplicate_ratings_removed,
        clean_ratings=len(clean_ratings),
        clean_users=len(user_ids),
        clean_items=len(item_ids),
        positive_ratings=positive_ratings,
        non_positive_ratings=non_positive_ratings,
        rating_distribution=rating_dist,
        sparsity=sparsity,
    )

    return CleanDataset(
        movies=movies,
        ratings=clean_ratings,
        original_to_canonical_id=original_to_canonical_id,
        genre_names=genre_names,
        stats=stats,
        input_hashes=input_hashes or {},
        user_ids=user_ids,
        item_ids=item_ids,
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
        X=X,
        seen=seen,
    )


def build_interaction_matrices(
    ratings: Iterable[RatingRecord],
    user_id_to_idx: dict[int, int],
    item_id_to_idx: dict[int, int],
    positive_threshold: int = POSITIVE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Build separate binary positive matrix X (float64) and all-rated mask Seen (bool)."""
    n_users = len(user_id_to_idx)
    n_items = len(item_id_to_idx)
    X = np.zeros((n_users, n_items), dtype=np.float64)
    seen = np.zeros((n_users, n_items), dtype=bool)

    for rec in ratings:
        u_idx = user_id_to_idx[rec.user_id]
        i_idx = item_id_to_idx[rec.movie_id]
        seen[u_idx, i_idx] = True
        if rec.rating >= positive_threshold:
            X[u_idx, i_idx] = 1.0

    return X, seen


def load_movielens_100k(raw_dir: Path) -> CleanDataset:
    """Load, hash, clean, and deduplicate MovieLens 100K from raw directory."""
    u_data_path = raw_dir / "u.data"
    u_item_path = raw_dir / "u.item"
    u_genre_path = raw_dir / "u.genre"

    for p in (u_data_path, u_item_path, u_genre_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Berkas MovieLens tidak ditemukan: {p}. "
                f"Pastikan data/raw/ml-100k/ berisi u.data, u.item, dan u.genre."
            )

    input_hashes = {
        "u.data": compute_file_sha256(u_data_path),
        "u.item": compute_file_sha256(u_item_path),
        "u.genre": compute_file_sha256(u_genre_path),
    }

    genre_names = parse_genres(u_genre_path)
    raw_items = parse_raw_items(u_item_path, genre_names)
    raw_ratings = parse_raw_ratings(u_data_path)
    return clean_and_deduplicate(
        raw_items=raw_items,
        raw_ratings=raw_ratings,
        genre_names=genre_names,
        input_hashes=input_hashes,
    )


def save_processed_dataset(dataset: CleanDataset, processed_dir: Path) -> dict[str, Path]:
    """Export cleaned ratings, canonical movies, ID mappings, and cleaning statistics."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    ratings_path = processed_dir / "clean_ratings.csv"
    with ratings_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "movie_id", "rating", "timestamp", "original_item_id"])
        for r in dataset.ratings:
            writer.writerow([r.user_id, r.movie_id, r.rating, r.timestamp, r.original_item_id])

    movies_path = processed_dir / "movies.json"
    movies_payload = [asdict(dataset.movies[int(mid)]) for mid in dataset.item_ids]
    movies_path.write_text(
        json.dumps(movies_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    mapping_path = processed_dir / "id_mapping.json"
    mapping_payload = {
        "original_to_canonical_id": {
            str(k): v for k, v in sorted(dataset.original_to_canonical_id.items())
        },
        "user_ids": [int(uid) for uid in dataset.user_ids],
        "item_ids": [int(iid) for iid in dataset.item_ids],
    }
    mapping_path.write_text(
        json.dumps(mapping_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stats_path = processed_dir / "cleaning_stats.json"
    stats_payload = {
        "stats": asdict(dataset.stats),
        "input_hashes": dataset.input_hashes,
        "rules": {
            "exclude_title": "unknown (case-insensitive)",
            "canonical_movie_id": "min(original_item_id) per identical (base_title, year)",
            "duplicate_rating_tie_break": "latest timestamp, then smallest original_item_id",
            "positive_threshold": POSITIVE_THRESHOLD,
        },
    }
    stats_path.write_text(
        json.dumps(stats_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "clean_ratings": ratings_path,
        "movies": movies_path,
        "id_mapping": mapping_path,
        "cleaning_stats": stats_path,
    }
