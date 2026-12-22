"""Image helpers: dimension parsing, fetching, and per-provider token formulas."""
from __future__ import annotations

import base64
import binascii
import math
import re
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import httpx

from .models import EstimateContext

Size = Tuple[int, int]

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+)?(?:;[^,]*)?;base64,(?P<data>.*)$", re.S)


# --------------------------------------------------------------------------- #
# Header parsing
# --------------------------------------------------------------------------- #
def image_size_from_bytes(data: bytes) -> Optional[Size]:
    """Return (width, height) by reading the file header. Supports PNG, JPEG, GIF, WebP, BMP."""
    if len(data) < 10:
        return None
    # PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    # GIF
    if data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        return int(w), int(h)
    # BMP
    if data[:2] == b"BM" and len(data) >= 26:
        w, h = struct.unpack("<ii", data[18:26])
        return abs(int(w)), abs(int(h))
    # WebP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return int(w & 0x3FFF), int(h & 0x3FFF)
        if chunk == b"VP8L" and len(data) >= 25:
            b = data[21:25]
            w = 1 + (((b[1] & 0x3F) << 8) | b[0])
            h = 1 + (((b[3] & 0x0F) << 10) | (b[2] << 2) | ((b[1] & 0xC0) >> 6))
            return int(w), int(h)
        if chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return int(w), int(h)
        return None
    # JPEG
    if data[:2] == b"\xff\xd8":
        return _jpeg_size(data)
    return None


_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _jpeg_size(data: bytes) -> Optional[Size]:
    i = 2
    n = len(data)
    while i < n:
        # Skip to next marker.
        while i < n and data[i] != 0xFF:
            i += 1
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            return None
        marker = data[i]
        i += 1
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue  # markers without a length field
        if marker == 0xD9:
            return None
        if i + 2 > n:
            return None
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if marker in _JPEG_SOF:
            if i + 7 > n:
                return None
            h, w = struct.unpack(">HH", data[i + 3 : i + 7])
            return int(w), int(h)
        i += seg_len
    return None


def decode_base64(data: str) -> Optional[bytes]:
    s = re.sub(r"\s+", "", data or "")
    if not s:
        return None
    s += "=" * (-len(s) % 4)
    try:
        return base64.b64decode(s, validate=False)
    except (binascii.Error, ValueError):
        try:
            return base64.urlsafe_b64decode(s)
        except (binascii.Error, ValueError):
            return None


def size_from_base64(data: str) -> Optional[Size]:
    raw = decode_base64(data)
    return image_size_from_bytes(raw) if raw else None


def parse_data_url(url: str) -> Optional[Tuple[Optional[str], str]]:
    m = _DATA_URL_RE.match(url or "")
    if not m:
        return None
    return m.group("mime"), m.group("data")


async def fetch_image_size(url: str, ctx: EstimateContext) -> Optional[Size]:
    """Download (a prefix of) an image and parse its header, with timeout and size cap."""
    cache: Dict[str, Optional[Size]] = getattr(ctx, "_image_cache", None)  # type: ignore[assignment]
    if cache is None:
        cache = {}
        setattr(ctx, "_image_cache", cache)
    if url in cache:
        return cache[url]

    result: Optional[Size] = None
    s = ctx.settings
    if not url.lower().startswith(("http://", "https://")):
        ctx.warn(f"Unsupported image URL scheme, size unknown: {url[:80]}")
    else:
        try:
            buf = bytearray()
            async with ctx.http.stream(
                "GET", url, timeout=s.image_fetch_timeout, follow_redirects=True
            ) as resp:
                if resp.status_code >= 400:
                    ctx.warn(f"Image download failed (HTTP {resp.status_code}): {url[:80]}")
                else:
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        result = image_size_from_bytes(bytes(buf))
                        if result is not None:
                            break
                        if len(buf) >= s.image_fetch_max_bytes:
                            ctx.warn(f"Image exceeds size limit ({s.image_fetch_max_bytes} bytes): {url[:80]}")
                            break
                    if result is None and len(buf) < s.image_fetch_max_bytes:
                        ctx.warn(f"Could not parse image header: {url[:80]}")
        except (httpx.HTTPError, OSError) as exc:
            ctx.warn(f"Image download failed ({type(exc).__name__}): {url[:80]}")
    cache[url] = result
    return result


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OpenAITileCost:
    base: int
    tile: int


@dataclass(frozen=True)
class OpenAIPatchCost:
    multiplier: float
    max_patches: int = 1536


# Ordered: first prefix match wins, so more specific names come first.
_OPENAI_IMAGE_COSTS = (
    ("gpt-4o-mini", OpenAITileCost(2833, 5667)),
    ("gpt-4.1-nano", OpenAIPatchCost(2.46)),
    ("gpt-4.1-mini", OpenAIPatchCost(1.62)),
    ("gpt-5-nano", OpenAIPatchCost(2.46)),
    ("gpt-5-mini", OpenAIPatchCost(1.62)),
    ("o4-mini", OpenAIPatchCost(1.72)),
    ("gpt-5", OpenAITileCost(70, 140)),
    ("o1", OpenAITileCost(75, 150)),
    ("o3", OpenAITileCost(75, 150)),
    ("computer-use-preview", OpenAITileCost(65, 129)),
)
_OPENAI_DEFAULT_COST = OpenAITileCost(85, 170)  # gpt-4o, gpt-4.1, gpt-4.5, ...


def openai_image_cost_for(model: Optional[str]):
    name = (model or "").lower()
    for prefix, cost in _OPENAI_IMAGE_COSTS:
        if name.startswith(prefix):
            return cost
    return _OPENAI_DEFAULT_COST


def openai_image_tokens(size: Optional[Size], detail: str, model: Optional[str]) -> int:
    cost = openai_image_cost_for(model)
    detail = (detail or "auto").lower()

    if isinstance(cost, OpenAIPatchCost):
        w, h = size if size else (1024, 1024)
        return _openai_patch_tokens(w, h, cost)

    if detail == "low":
        return cost.base
    w, h = size if size else (1024, 1024)
    w, h = float(w), float(h)
    # 1) fit inside 2048 x 2048
    if max(w, h) > 2048:
        r = 2048.0 / max(w, h)
        w, h = w * r, h * r
    # 2) shortest side -> 768 (downscale only)
    if min(w, h) > 768:
        r = 768.0 / min(w, h)
        w, h = w * r, h * r
    tiles = math.ceil(w / 512.0) * math.ceil(h / 512.0)
    return cost.base + cost.tile * tiles


def _openai_patch_tokens(w: int, h: int, cost: OpenAIPatchCost) -> int:
    patch = 32
    patches = math.ceil(w / patch) * math.ceil(h / patch)
    if patches > cost.max_patches:
        r = math.sqrt(patch * patch * cost.max_patches / float(w * h))
        r = r * min(
            math.floor(w * r / patch) / (w * r / patch),
            math.floor(h * r / patch) / (h * r / patch),
        )
        rw, rh = w * r, h * r
        patches = min(math.ceil(rw / patch) * math.ceil(rh / patch), cost.max_patches)
    return int(math.ceil(patches * cost.multiplier))


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #
CLAUDE_MAX_EDGE = 1568
CLAUDE_MAX_TOKENS = 1600


def claude_image_tokens(size: Optional[Size]) -> int:
    if not size:
        return CLAUDE_MAX_TOKENS
    w, h = float(size[0]), float(size[1])
    if w <= 0 or h <= 0:
        return 0
    scale = 1.0
    if max(w, h) > CLAUDE_MAX_EDGE:
        scale = CLAUDE_MAX_EDGE / max(w, h)
    # Also shrink if the area would still exceed ~1600 tokens.
    area_limit = CLAUDE_MAX_TOKENS * 750.0
    if (w * scale) * (h * scale) > area_limit:
        scale = min(scale, math.sqrt(area_limit / (w * h)))
    w, h = int(w * scale), int(h * scale)
    return min(int(math.ceil(w * h / 750.0)), CLAUDE_MAX_TOKENS)


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
GEMINI_TOKENS_PER_TILE = 258
GEMINI_SMALL_EDGE = 384
GEMINI_TILE = 768


def gemini_image_tokens(size: Optional[Size]) -> int:
    if not size:
        return GEMINI_TOKENS_PER_TILE
    w, h = size
    if w <= GEMINI_SMALL_EDGE and h <= GEMINI_SMALL_EDGE:
        return GEMINI_TOKENS_PER_TILE
    tiles = math.ceil(w / GEMINI_TILE) * math.ceil(h / GEMINI_TILE)
    return GEMINI_TOKENS_PER_TILE * max(tiles, 1)
