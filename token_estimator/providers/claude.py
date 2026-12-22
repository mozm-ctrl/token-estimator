"""Anthropic Messages request -> local token estimate."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..image import claude_image_tokens, fetch_image_size, size_from_base64
from ..models import Breakdown, EstimateContext, LocalEstimate
from ..textcount import approx_text_tokens, to_json_text


def max_output_tokens(body: Dict[str, Any]) -> Optional[int]:
    v = body.get("max_tokens")
    return v if isinstance(v, int) else None


def _text(text: str, ctx: EstimateContext) -> int:
    return approx_text_tokens(text or "", ctx.settings.claude_text)


async def _image_block_tokens(block: Dict[str, Any], ctx: EstimateContext) -> int:
    source = block.get("source") or {}
    stype = source.get("type")
    size = None
    if stype == "base64":
        size = size_from_base64(source.get("data", ""))
        if size is None:
            ctx.warn("Could not parse base64 image header; assumed max (1600 tokens).")
    elif stype == "url":
        size = await fetch_image_size(source.get("url", ""), ctx)
        if size is None:
            ctx.warn("Image size unknown; assumed max (1600 tokens).")
    else:
        ctx.warn(f"Claude image source type '{stype}' not resolvable; assumed max (1600 tokens).")
    return claude_image_tokens(size)


async def _content_tokens(content: Any, ctx: EstimateContext, bd: Breakdown) -> None:
    if content is None:
        return
    if isinstance(content, str):
        bd.text += _text(content, ctx)
        return
    if not isinstance(content, list):
        bd.text += _text(to_json_text(content), ctx)
        return
    for block in content:
        if isinstance(block, str):
            bd.text += _text(block, ctx)
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            bd.text += _text(block.get("text", ""), ctx)
        elif btype == "image":
            bd.image += await _image_block_tokens(block, ctx)
        elif btype == "tool_use":
            bd.text += _text(block.get("name", ""), ctx)
            bd.text += _text(to_json_text(block.get("input", {})), ctx)
        elif btype == "tool_result":
            await _content_tokens(block.get("content"), ctx, bd)
        elif btype == "thinking":
            bd.text += _text(block.get("thinking", ""), ctx)
        elif btype == "document":
            src = block.get("source") or {}
            if src.get("type") == "text":
                bd.text += _text(src.get("data", ""), ctx)
            elif src.get("type") == "content":
                await _content_tokens(src.get("content"), ctx, bd)
            else:
                ctx.warn("Claude PDF/document blocks are not counted locally (configure ANTHROPIC_API_KEY).")
        else:
            bd.text += _text(to_json_text(block), ctx)


async def estimate(body: Dict[str, Any], ctx: EstimateContext) -> LocalEstimate:
    model = body.get("model")
    s = ctx.settings
    bd = Breakdown()

    await _content_tokens(body.get("system"), ctx, bd)

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        bd.overhead += s.claude_tokens_per_message
        await _content_tokens(msg.get("content"), ctx, bd)

    tools = body.get("tools")
    if tools:
        bd.tools += _text(to_json_text(tools), ctx)
        choice = (body.get("tool_choice") or {}).get("type", "auto") if isinstance(body.get("tool_choice"), dict) else "auto"
        bd.overhead += s.claude_tool_system_prompt_any if choice in ("any", "tool") else s.claude_tool_system_prompt_auto

    return LocalEstimate("claude", model, bd, max_output_tokens(body))
