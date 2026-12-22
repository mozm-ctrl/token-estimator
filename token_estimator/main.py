"""FastAPI application."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Query, Request

from . import __version__
from .config import get_settings
from .estimator import estimate_tokens


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient()
    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(
    title="Token Estimator",
    version=__version__,
    description="Estimate input tokens for OpenAI / Claude / Gemini native request bodies.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> Dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "official_api": {
            "claude": bool(s.anthropic_api_key),
            "gemini": bool(s.gemini_api_key),
        },
    }


@app.post("/v1/tokens/estimate")
async def estimate(
    request: Request,
    body: Dict[str, Any] = Body(..., description="Native OpenAI / Claude / Gemini request body"),
    provider: Optional[str] = Query(None, description="openai | claude | gemini; skips auto-detection"),
    video_duration: Optional[float] = Query(
        None, ge=0, description="Video length in seconds when the request carries no video metadata"
    ),
    official: bool = Query(True, description="Set false to force local estimation"),
) -> Dict[str, Any]:
    try:
        return await estimate_tokens(
            body,
            provider=provider,
            video_duration=video_duration,
            use_official=official,
            http=request.app.state.http,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
