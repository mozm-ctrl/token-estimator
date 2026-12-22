"""Top-level estimate pipeline: detect -> local estimate -> (optional) official API."""
from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

from .config import Settings, get_settings
from .detect import detect_provider, normalize_provider
from .models import EstimateContext
from .official import try_official
from .providers import claude, gemini, openai

_ESTIMATORS = {"openai": openai.estimate, "claude": claude.estimate, "gemini": gemini.estimate}


async def estimate_tokens(
    body: Dict[str, Any],
    provider: Optional[str] = None,
    video_duration: Optional[float] = None,
    use_official: bool = True,
    settings: Optional[Settings] = None,
    http: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    settings = settings or get_settings()
    own_client = http is None
    client = http or httpx.AsyncClient()
    try:
        ctx = EstimateContext(settings=settings, http=client, video_duration=video_duration)
        resolved = normalize_provider(provider) if provider else detect_provider(body)
        if resolved is None:
            raise ValueError(f"Unknown provider '{provider}'. Use openai, claude or gemini.")

        local = await _ESTIMATORS[resolved](body, ctx)
        result: Dict[str, Any] = {
            "provider": resolved,
            "model": local.model,
            "input_tokens": local.breakdown.total,
            "breakdown": local.breakdown.to_dict(),
            "max_output_tokens": local.max_output_tokens,
            "method": "local_estimate",
        }
        if use_official and resolved in ("claude", "gemini"):
            official = await try_official(resolved, body, ctx)
            if official is not None:
                result["method"] = "official_api"
                result["local_estimate"] = result["input_tokens"]
                result["input_tokens"] = official
        if ctx.warnings:
            result["warnings"] = ctx.warnings
        return result
    finally:
        if own_client:
            await client.aclose()
