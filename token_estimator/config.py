"""Runtime configuration, read from environment variables.

Settings are read on every request (not cached at import time) so they can be
changed without code edits and overridden easily in tests.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    return int(_float(name, float(default)))


def _str(name: str) -> Optional[str]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    return raw.strip()


@dataclass(frozen=True)
class TextCoefficients:
    """Coefficients for the approximate (non-tiktoken) text counter.

    tokens ~= cjk_chars * cjk_tokens_per_char + other_chars / other_chars_per_token
    """

    cjk_tokens_per_char: float
    other_chars_per_token: float


@dataclass(frozen=True)
class Settings:
    # Official API keys (optional). When missing, local estimation is used.
    anthropic_api_key: Optional[str]
    gemini_api_key: Optional[str]
    anthropic_base_url: str
    gemini_base_url: str
    anthropic_version: str
    official_api_timeout: float
    default_claude_model: str
    default_gemini_model: str

    # Approximate text counting.
    claude_text: TextCoefficients
    gemini_text: TextCoefficients

    # Per-message structural overhead.
    openai_tokens_per_message: int
    openai_reply_priming: int
    claude_tokens_per_message: int
    gemini_tokens_per_message: int
    # Hidden system prompt Anthropic injects when `tools` are present.
    claude_tool_system_prompt_auto: int
    claude_tool_system_prompt_any: int

    # Media.
    gemini_video_tokens_per_second: float
    gemini_audio_tokens_per_second: float
    image_fetch_timeout: float
    image_fetch_max_bytes: int


def get_settings() -> Settings:
    return Settings(
        anthropic_api_key=_str("ANTHROPIC_API_KEY"),
        gemini_api_key=_str("GEMINI_API_KEY") or _str("GOOGLE_API_KEY"),
        anthropic_base_url=_str("ANTHROPIC_BASE_URL") or "https://api.anthropic.com",
        gemini_base_url=_str("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com",
        anthropic_version=_str("ANTHROPIC_VERSION") or "2023-06-01",
        official_api_timeout=_float("OFFICIAL_API_TIMEOUT", 10.0),
        default_claude_model=_str("DEFAULT_CLAUDE_MODEL") or "claude-sonnet-4-5",
        default_gemini_model=_str("DEFAULT_GEMINI_MODEL") or "gemini-2.5-flash",
        claude_text=TextCoefficients(
            cjk_tokens_per_char=_float("CLAUDE_CJK_TOKENS_PER_CHAR", 1.0),
            other_chars_per_token=_float("CLAUDE_OTHER_CHARS_PER_TOKEN", 4.0),
        ),
        gemini_text=TextCoefficients(
            cjk_tokens_per_char=_float("GEMINI_CJK_TOKENS_PER_CHAR", 1.0),
            other_chars_per_token=_float("GEMINI_OTHER_CHARS_PER_TOKEN", 4.0),
        ),
        openai_tokens_per_message=_int("OPENAI_TOKENS_PER_MESSAGE", 3),
        openai_reply_priming=_int("OPENAI_REPLY_PRIMING", 3),
        claude_tokens_per_message=_int("CLAUDE_TOKENS_PER_MESSAGE", 3),
        gemini_tokens_per_message=_int("GEMINI_TOKENS_PER_MESSAGE", 0),
        claude_tool_system_prompt_auto=_int("CLAUDE_TOOL_SYSTEM_PROMPT_AUTO", 346),
        claude_tool_system_prompt_any=_int("CLAUDE_TOOL_SYSTEM_PROMPT_ANY", 313),
        gemini_video_tokens_per_second=_float("GEMINI_VIDEO_TOKENS_PER_SECOND", 263.0),
        gemini_audio_tokens_per_second=_float("GEMINI_AUDIO_TOKENS_PER_SECOND", 32.0),
        image_fetch_timeout=_float("IMAGE_FETCH_TIMEOUT", 5.0),
        image_fetch_max_bytes=_int("IMAGE_FETCH_MAX_BYTES", 10 * 1024 * 1024),
    )
