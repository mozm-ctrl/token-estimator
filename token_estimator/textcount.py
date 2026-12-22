"""Approximate text token counting for providers without a public tokenizer."""
from __future__ import annotations

import json
import math
from typing import Any

from .config import TextCoefficients

# Code point ranges treated as "CJK-like" (roughly one token per character).
_CJK_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x2E80, 0x2FDF),  # CJK radicals
    (0x3000, 0x303F),  # CJK symbols and punctuation
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3100, 0x31FF),  # Bopomofo, Hangul compat, Katakana ext
    (0x3400, 0x4DBF),  # CJK Ext A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF00, 0xFFEF),  # Full-width forms
    (0x20000, 0x2FA1F),  # CJK Ext B-F, compat supplement
)


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def approx_text_tokens(text: str, coeff: TextCoefficients) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if is_cjk(ch))
    other = len(text) - cjk
    per_token = coeff.other_chars_per_token if coeff.other_chars_per_token > 0 else 4.0
    return int(math.ceil(cjk * coeff.cjk_tokens_per_char + other / per_token))


def to_json_text(value: Any) -> str:
    """Compact JSON used when a structured value (tool schema, args) is counted as text."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
