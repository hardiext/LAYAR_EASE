"""Build-time artifact generator for deploying the LAYAR FastAPI backend on Vercel."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DATA_DIR,
    DEFAULT_RAW_DATA_DIR,
)
from ml.data import download_movielens_100k
from ml.train import run_training_pipeline


def main() -> None:
    manifest_path = DEFAULT_ARTIFACTS_DIR / "manifest.json"
    if not manifest_path.exists():
        print("[LAYAR Vercel Build] Downloading MovieLens 100K dataset...")
        download_movielens_100k(DEFAULT_RAW_DATA_DIR)
        print("[LAYAR Vercel Build] Training baseline EASE (lambda=100) artifacts...")
        summary = run_training_pipeline(
            raw_dir=DEFAULT_RAW_DATA_DIR,
            processed_dir=DEFAULT_PROCESSED_DATA_DIR,
            artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        )
        print(
            "[LAYAR Vercel Build] Artifacts ready:",
            summary["manifest_path"],
            "status=",
            summary["pdf_data_reproduction_status"],
        )

    # Remove intermediate raw/processed datasets so the serverless bundle stays lean.
    for temp_dir in (DEFAULT_RAW_DATA_DIR.parent, DEFAULT_PROCESSED_DATA_DIR):
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
