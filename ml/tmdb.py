"""Optional TMDB metadata enrichment and deterministic cache for LAYAR.

Rules:
- Strictly optional; never required for local offline demo.
- Never used as a feature of the EASE model (zero effect on scores or ranking).
- Matches exact (title, year) deterministically; marks ambiguous ties without guessing.
- Never borrows another movie's poster when unavailable.
- Preserves mandatory TMDB attribution.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ml.artifacts import load_artifacts
from ml.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_PROCESSED_DATA_DIR
from ml.data import MovieRecord

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p"
TMDB_ATTRIBUTION = (
    "Data poster dan sinopsis berasal dari TMDB. "
    "Produk ini menggunakan TMDB API namun tidak didukung atau disertifikasi oleh TMDB."
)

NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class MovieMetadataRecord:
    """Cached optional TMDB metadata for a canonical LAYAR movie_id."""

    movie_id: int
    tmdb_id: int | None
    match_status: str  # "verified" | "ambiguous" | "not_found" | "unmatched"
    poster_path: str | None
    backdrop_path: str | None
    overview: str | None
    trailer_url: str | None
    tmdb_title: str | None
    tmdb_release_year: int | None
    attribution: str = TMDB_ATTRIBUTION
    fetched_at: str = ""

    def to_api_dict(self) -> dict | None:
        """Convert verified metadata into public API payload (None when not verified)."""
        if self.match_status != "verified":
            return None
        return {
            "tmdb_id": self.tmdb_id,
            "match_status": self.match_status,
            "poster_url": f"{TMDB_IMAGE_BASE}/w500{self.poster_path}" if self.poster_path else None,
            "backdrop_url": (
                f"{TMDB_IMAGE_BASE}/w1280{self.backdrop_path}" if self.backdrop_path else None
            ),
            "overview": self.overview or None,
            "trailer_url": self.trailer_url or None,
            "attribution": self.attribution,
        }


def normalize_title_for_exact_match(title: str) -> str:
    """Normalize punctuation and casing strictly for exact title equality checks (no fuzzy matching)."""
    return NON_ALNUM_PATTERN.sub(" ", title.strip().casefold()).strip()


def _extract_release_year(release_date: str | None) -> int | None:
    if not release_date or len(release_date) < 4:
        return None
    prefix = release_date[:4]
    return int(prefix) if prefix.isdigit() else None


def select_verified_tmdb_match(
    movie: MovieRecord,
    candidates: list[dict],
) -> tuple[str, dict | None]:
    """Deterministically select an exact (title, year) TMDB match or flag ambiguous/not_found.

    - Requires exact normalized title match (against TMDB title or original_title) AND exact year match.
    - If exactly 1 candidate matches -> ("verified", candidate).
    - If >1 candidates match equally -> ("ambiguous", None) without guessing.
    - If 0 candidates match -> ("not_found", None).
    """
    if movie.year is None:
        return "not_found", None

    target_norm = normalize_title_for_exact_match(movie.title)
    exact_matches: list[dict] = []

    for cand in candidates:
        cand_year = _extract_release_year(cand.get("release_date"))
        if cand_year != movie.year:
            continue
        cand_titles = {
            normalize_title_for_exact_match(str(cand.get("title") or "")),
            normalize_title_for_exact_match(str(cand.get("original_title") or "")),
        }
        if target_norm in cand_titles:
            exact_matches.append(cand)

    if len(exact_matches) == 1:
        return "verified", exact_matches[0]
    if len(exact_matches) > 1:
        return "ambiguous", None
    return "not_found", None


def extract_youtube_trailer_url(videos_payload: dict) -> str | None:
    """Extract an official YouTube trailer URL if available."""
    results = videos_payload.get("results", [])
    official = [
        v
        for v in results
        if v.get("site") == "YouTube"
        and v.get("type") == "Trailer"
        and v.get("key")
    ]
    if not official:
        return None
    official.sort(key=lambda v: (not bool(v.get("official")), str(v.get("id", ""))))
    return f"https://www.youtube.com/watch?v={official[0]['key']}"


def fetch_tmdb_metadata_for_movie(
    movie: MovieRecord,
    api_key: str,
    client: httpx.Client,
) -> MovieMetadataRecord:
    """Query TMDB API for one movie with exact (title, year) matching and optional trailer lookup."""
    now_iso = datetime.now(UTC).isoformat()
    params: dict[str, str | int] = {
        "api_key": api_key,
        "query": movie.title,
        "include_adult": "false",
    }
    if movie.year is not None:
        params["primary_release_year"] = movie.year

    resp = client.get(f"{TMDB_API_BASE}/search/movie", params=params)
    resp.raise_for_status()
    payload = resp.json()
    status, matched = select_verified_tmdb_match(movie, payload.get("results", []))

    if status != "verified" or matched is None:
        return MovieMetadataRecord(
            movie_id=movie.movie_id,
            tmdb_id=None,
            match_status=status,
            poster_path=None,
            backdrop_path=None,
            overview=None,
            trailer_url=None,
            tmdb_title=None,
            tmdb_release_year=None,
            fetched_at=now_iso,
        )

    tmdb_id = int(matched["id"])
    trailer_url: str | None = None
    try:
        v_resp = client.get(
            f"{TMDB_API_BASE}/movie/{tmdb_id}/videos",
            params={"api_key": api_key},
        )
        if v_resp.status_code == 200:
            trailer_url = extract_youtube_trailer_url(v_resp.json())
    except httpx.HTTPError:
        trailer_url = None

    return MovieMetadataRecord(
        movie_id=movie.movie_id,
        tmdb_id=tmdb_id,
        match_status="verified",
        poster_path=matched.get("poster_path") or None,
        backdrop_path=matched.get("backdrop_path") or None,
        overview=(matched.get("overview") or "").strip() or None,
        trailer_url=trailer_url,
        tmdb_title=matched.get("title") or None,
        tmdb_release_year=_extract_release_year(matched.get("release_date")),
        fetched_at=now_iso,
    )


def load_metadata_cache(cache_path: Path) -> dict[int, MovieMetadataRecord]:
    """Load local cached TMDB metadata JSON if present; returns empty dict if absent."""
    if not cache_path.exists():
        return {}
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    entries = raw.get("movies", raw) if isinstance(raw, dict) else []
    out: dict[int, MovieMetadataRecord] = {}
    for item in entries:
        rec = MovieMetadataRecord(
            movie_id=int(item["movie_id"]),
            tmdb_id=int(item["tmdb_id"]) if item.get("tmdb_id") is not None else None,
            match_status=str(item.get("match_status", "unmatched")),
            poster_path=item.get("poster_path"),
            backdrop_path=item.get("backdrop_path"),
            overview=item.get("overview"),
            trailer_url=item.get("trailer_url"),
            tmdb_title=item.get("tmdb_title"),
            tmdb_release_year=(
                int(item["tmdb_release_year"])
                if item.get("tmdb_release_year") is not None
                else None
            ),
            attribution=str(item.get("attribution", TMDB_ATTRIBUTION)),
            fetched_at=str(item.get("fetched_at", "")),
        )
        out[rec.movie_id] = rec
    return out


def save_metadata_cache(cache: dict[int, MovieMetadataRecord], cache_path: Path) -> Path:
    """Persist TMDB metadata cache deterministically sorted by movie_id."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"verified": 0, "ambiguous": 0, "not_found": 0, "unmatched": 0}
    ordered = []
    for mid in sorted(cache.keys()):
        rec = cache[mid]
        counts[rec.match_status] = counts.get(rec.match_status, 0) + 1
        ordered.append(asdict(rec))

    payload = {
        "updated_at": datetime.now(UTC).isoformat(),
        "attribution": TMDB_ATTRIBUTION,
        "counts": counts,
        "movies": ordered,
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache_path


def enrich_movies_with_tmdb(
    movies: dict[int, MovieRecord],
    cache_path: Path,
    api_key: str,
    movie_ids: list[int] | None = None,
    limit: int | None = None,
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Fetch and cache TMDB metadata for requested movies without overwriting existing cached entries."""
    cache = load_metadata_cache(cache_path)
    target_ids = movie_ids if movie_ids is not None else sorted(movies.keys())
    pending = [mid for mid in target_ids if mid in movies and mid not in cache]
    if limit is not None:
        pending = pending[:limit]

    owned_client = client is None
    http_client = client or httpx.Client(timeout=15.0)
    fetched = 0
    try:
        for mid in pending:
            cache[mid] = fetch_tmdb_metadata_for_movie(movies[mid], api_key, http_client)
            fetched += 1
    finally:
        if owned_client:
            http_client.close()

    save_metadata_cache(cache, cache_path)
    verified = sum(1 for r in cache.values() if r.match_status == "verified")
    ambiguous = sum(1 for r in cache.values() if r.match_status == "ambiguous")
    not_found = sum(1 for r in cache.values() if r.match_status == "not_found")
    return {
        "newly_fetched": fetched,
        "total_cached": len(cache),
        "verified": verified,
        "ambiguous": ambiguous,
        "not_found": not_found,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perkaya cache metadata film opsional dari TMDB (tidak memengaruhi skor EASE)."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_PROCESSED_DATA_DIR / "tmdb_metadata.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maksimum film baru yang diambil dalam satu eksekusi (default: 50).",
    )
    args = parser.parse_args()

    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "TMDB_API_KEY belum disetel di lingkungan. Metadata TMDB bersifat opsional; "
            "tanpa TMDB_API_KEY, aplikasi tetap memakai poster tipografi bawaan."
        )

    artifacts = load_artifacts(args.artifacts_dir)
    # Prioritize top recommendations of sample users + most popular movies so demo posters load fast
    from ml.model import recommend_for_user

    priority_ids: list[int] = []
    seen_ids: set[int] = set()
    for uid in (1, 42, 685, 943):
        if uid in artifacts.user_id_to_idx:
            rec = recommend_for_user(
                user_id=uid,
                user_id_to_idx=artifacts.user_id_to_idx,
                item_ids=artifacts.item_ids,
                movies=artifacts.movies,
                X=artifacts.X,
                seen=artifacts.seen,
                B=artifacts.B,
                popularity=artifacts.popularity,
                limit=20,
            )
            for it in rec.items:
                if it.movie_id not in seen_ids:
                    priority_ids.append(it.movie_id)
                    seen_ids.add(it.movie_id)

    for idx in sorted(
        range(len(artifacts.item_ids)),
        key=lambda i: (-int(artifacts.popularity[i]), int(artifacts.item_ids[i])),
    ):
        mid = int(artifacts.item_ids[idx])
        if mid not in seen_ids:
            priority_ids.append(mid)
            seen_ids.add(mid)

    summary = enrich_movies_with_tmdb(
        movies=artifacts.movies,
        cache_path=args.cache_path,
        api_key=api_key,
        movie_ids=priority_ids,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
