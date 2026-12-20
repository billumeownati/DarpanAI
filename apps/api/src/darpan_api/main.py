"""FastAPI application (Phase 0: health endpoint only)."""

from __future__ import annotations

from fastapi import FastAPI

from darpan import SCHEMA_VERSION, __version__

app = FastAPI(title="DarpanAI", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "schema_version": SCHEMA_VERSION}
