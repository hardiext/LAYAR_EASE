"""Portable clean release archive builder for LAYAR EASE (Phase 04B).

Usage (from repository root):
    python scripts/build-release-zip.py --output C:\\Temp\\LAYAR_EASE_Release_04B.zip

Writes the archive OUTSIDE the repository tree to prevent recursive packaging
and prints a JSON summary including file count, total size, and SHA-256 checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    ".next",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "logs",
    "coverage",
    ".turbo",
}

EXCLUDE_REL_PREFIXES = (
    "data/raw/",
    "data/processed/",
    "ml/artifacts/",
)

EXCLUDE_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "tsconfig.tsbuildinfo",
    "LAYAR_Antigravity.md",
    "LAYAR_Phase_04B.md",
}

EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".log")


def build_release_zip(repo_root: Path, output_zip: Path) -> dict:
    repo_resolved = repo_root.resolve()
    out_resolved = output_zip.resolve()
    if repo_resolved in out_resolved.parents:
        raise ValueError(
            f"Output ZIP ({out_resolved}) must be OUTSIDE the repository root ({repo_resolved}) "
            "to avoid recursive packaging."
        )
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    included: list[str] = []
    with zipfile.ZipFile(out_resolved, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(repo_resolved):
            # Prune excluded directories in-place
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in EXCLUDE_DIRS
                and not (
                    Path(dirpath, d)
                    .relative_to(repo_resolved)
                    .as_posix()
                    .rstrip("/")
                    + "/"
                ).startswith(EXCLUDE_REL_PREFIXES)
            )
            for fname in sorted(filenames):
                if fname in EXCLUDE_FILES or fname.endswith(EXCLUDE_SUFFIXES):
                    continue
                if fname.startswith(".env.") and fname != ".env.example":
                    continue
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(repo_resolved).as_posix()
                if any(rel.startswith(p) for p in EXCLUDE_REL_PREFIXES):
                    continue
                zf.write(fpath, arcname=rel)
                included.append(rel)

    sha256 = hashlib.sha256()
    with out_resolved.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)

    return {
        "repo_root": str(repo_resolved),
        "output_zip": str(out_resolved),
        "file_count": len(included),
        "size_bytes": out_resolved.stat().st_size,
        "sha256": sha256.hexdigest(),
        "contains_final_verification_json": "docs/final/Final_Verification.json" in included,
        "contains_release_04b_report_pdf": "docs/release-04b/Laporan_LAYAR_EASE_04B.pdf" in included,
        "contains_release_04b_qbank_pdf": "docs/release-04b/Tanya_Jawab_LAYAR_04B.pdf" in included,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean release ZIP for LAYAR EASE.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "LAYAR_EASE_Release_04B.zip",
        help="Output ZIP path (must be outside repo root).",
    )
    args = parser.parse_args()
    summary = build_release_zip(args.repo_root, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
