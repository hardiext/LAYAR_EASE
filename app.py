"""Vercel ASGI entrypoint for the LAYAR FastAPI backend."""

from __future__ import annotations

from apps.api.main import app

__all__ = ["app"]
