"""Detect which provider's native request format a JSON body uses."""
from __future__ import annotations

from typing import Any, Dict, Optional

PROVIDERS = ("openai", "claude", "gemini")

_ALIASES = {
    "openai": "openai",
    "gpt": "openai",
    "claude": "claude",
    "anthropic": "claude",
    "gemini": "gemini",
    "google": "gemini",
}


def normalize_provider(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    return _ALIASES.get(name.strip().lower())


def _iter_blocks(messages: Any):
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    yield msg, block


def detect_provider(body: Dict[str, Any]) -> str:
    """Rules (first match wins):

    1. ``contents[].parts`` present                             -> gemini
    2. ``messages`` + (top-level ``system`` or Claude-only blocks) -> claude
    3. ``messages`` with ``image_url`` / ``role: system`` / else  -> openai
    """
    contents = body.get("contents")
    if isinstance(contents, list) and any(isinstance(c, dict) and "parts" in c for c in contents):
        return "gemini"
    if isinstance(contents, dict) and "parts" in contents:
        return "gemini"
    if "systemInstruction" in body or "system_instruction" in body or "generationConfig" in body:
        return "gemini"

    messages = body.get("messages")
    if "system" in body:
        return "claude"
    for _msg, block in _iter_blocks(messages):
        btype = block.get("type")
        if btype in ("image", "document") and isinstance(block.get("source"), dict):
            return "claude"
        if btype in ("tool_use", "tool_result", "thinking", "redacted_thinking"):
            return "claude"
    # Claude-style tool definitions use `input_schema`.
    tools = body.get("tools")
    if isinstance(tools, list) and any(isinstance(t, dict) and "input_schema" in t for t in tools):
        return "claude"
    # Tiebreaker for plain-text bodies that match neither rule: trust the model name.
    model = str(body.get("model") or "").lower()
    if model.startswith(("claude", "anthropic")):
        return "claude"
    if model.startswith(("gemini", "models/gemini")):
        return "gemini"
    return "openai"
