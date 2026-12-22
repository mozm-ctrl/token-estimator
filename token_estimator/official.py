"""Official token counting endpoints (Anthropic count_tokens, Gemini countTokens)."""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import httpx

from .models import EstimateContext

# Fields accepted by Anthropic's /v1/messages/count_tokens.
_ANTHROPIC_FIELDS = ("model", "messages", "system", "tools", "tool_choice", "thinking", "mcp_servers")
# Fields accepted by Gemini's countTokens inside generateContentRequest.
_GEMINI_FIELDS = (
    "contents",
    "systemInstruction",
    "system_instruction",
    "tools",
    "toolConfig",
    "tool_config",
    "cachedContent",
    "generationConfig",
    "generation_config",
)


class OfficialAPIError(Exception):
    pass


async def anthropic_count_tokens(body: Dict[str, Any], ctx: EstimateContext) -> int:
    s = ctx.settings
    payload = {k: body[k] for k in _ANTHROPIC_FIELDS if k in body}
    payload.setdefault("model", s.default_claude_model)
    resp = await ctx.http.post(
        f"{s.anthropic_base_url.rstrip('/')}/v1/messages/count_tokens",
        json=payload,
        headers={
            "x-api-key": s.anthropic_api_key or "",
            "anthropic-version": s.anthropic_version,
            "content-type": "application/json",
        },
        timeout=s.official_api_timeout,
    )
    if resp.status_code >= 400:
        raise OfficialAPIError(f"Anthropic count_tokens HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    tokens = data.get("input_tokens")
    if not isinstance(tokens, int):
        raise OfficialAPIError("Anthropic count_tokens returned no input_tokens")
    return tokens


async def gemini_count_tokens(body: Dict[str, Any], ctx: EstimateContext) -> int:
    s = ctx.settings
    model: Optional[str] = body.get("model") or s.default_gemini_model
    model_path = model if model.startswith("models/") else f"models/{model}"
    request = {k: copy.deepcopy(body[k]) for k in _GEMINI_FIELDS if k in body}
    request["model"] = model_path
    resp = await ctx.http.post(
        f"{s.gemini_base_url.rstrip('/')}/v1beta/{model_path}:countTokens",
        json={"generateContentRequest": request},
        headers={"x-goog-api-key": s.gemini_api_key or "", "content-type": "application/json"},
        timeout=s.official_api_timeout,
    )
    if resp.status_code >= 400:
        raise OfficialAPIError(f"Gemini countTokens HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    tokens = data.get("totalTokens")
    if not isinstance(tokens, int):
        raise OfficialAPIError("Gemini countTokens returned no totalTokens")
    return tokens


async def try_official(provider: str, body: Dict[str, Any], ctx: EstimateContext) -> Optional[int]:
    """Return the official count, or None when not configured / failed (with a warning)."""
    s = ctx.settings
    try:
        if provider == "claude" and s.anthropic_api_key:
            return await anthropic_count_tokens(body, ctx)
        if provider == "gemini" and s.gemini_api_key:
            return await gemini_count_tokens(body, ctx)
    except (OfficialAPIError, httpx.HTTPError, ValueError) as exc:
        ctx.warn(f"Official API failed, fell back to local estimate: {exc}")
    return None
