"""Gemini generateContent request -> local token estimate."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from ..image import fetch_image_size, gemini_image_tokens, size_from_base64
from ..models import Breakdown, EstimateContext, LocalEstimate
from ..textcount import approx_text_tokens, to_json_text

GEMINI_FRAME_TOKENS = 258
_DURATION_RE =re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*s?\s*$")


def max_output_tokens(body: Dict[str, Any]) -> Optional[int]:
    gc = body.get("generationConfig") or body.get("generation_config") or {}
    v = gc.get("maxOutputTokens", gc.get("max_output_tokens")) if isinstance(gc, dict) else None
    return v if isinstance(v, int) else None


def parse_duration(value: Any) -> Optional[float]:
    """Parse protobuf Duration strings like '12.5s' or plain numbers."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = _DURATION_RE.match(value)
        if m:
            return float(m.group(1))
    return None


def _video_duration_from_part(part: Dict[str, Any]) -> Optional[float]:
    vm = part.get("videoMetadata") or part.get("video_metadata") or {}
    start = parse_duration(vm.get("startOffset", vm.get("start_offset")))
    end = parse_duration(vm.get("endOffset", vm.get("end_offset")))
    if end is not None:
        return max(end - (start or 0.0), 0.0)
    for key in ("duration", "durationSeconds", "duration_seconds"):
        d = parse_duration(vm.get(key))
        if d is not None:
            return d
    return None


def _video_fps(part: Dict[str, Any]) -> Optional[float]:
    vm = part.get("videoMetadata") or part.get("video_metadata") or {}
    fps = vm.get("fps")
    return float(fps) if isinstance(fps, (int, float)) and fps > 0 else None


def _text(text: str, ctx: EstimateContext) -> int:
    return approx_text_tokens(text or "", ctx.settings.gemini_text)


def _mime(part_data: Dict[str, Any]) -> str:
    return (part_data.get("mimeType") or part_data.get("mime_type") or "").lower()


async def _part_tokens(part: Any, ctx: EstimateContext, bd: Breakdown, video_seen: List[int]) -> None:
    if not isinstance(part, dict):
        return
    s = ctx.settings
    if "text" in part:
        bd.text += _text(part.get("text") or "", ctx)
        return

    inline = part.get("inlineData") or part.get("inline_data")
    file_data = part.get("fileData") or part.get("file_data")
    media = inline or file_data
    if isinstance(media, dict):
        mime = _mime(media)
        if mime.startswith("image/"):
            size = None
            if inline:
                size = size_from_base64(inline.get("data", ""))
            else:
                uri = file_data.get("fileUri") or file_data.get("file_uri") or ""
                if uri.startswith(("http://", "https://")) and "generativelanguage.googleapis.com" not in uri:
                    size = await fetch_image_size(uri, ctx)
            if size is None:
                ctx.warn("Image size unknown; counted as a single 258-token tile.")
            bd.image += gemini_image_tokens(size)
        elif mime.startswith("video/"):
            video_seen[0] += 1
            duration = _video_duration_from_part(part)
            if duration is None and ctx.video_duration is not None:
                duration = ctx.video_duration
            if duration is None:
                ctx.warn(
                    "Video duration not found in request (videoMetadata.startOffset/endOffset); "
                    "video tokens counted as 0. Pass ?video_duration=<seconds> to include it."
                )
                return
            # Default sampling is 1 frame/s, giving ~263 tokens per second of video
            # (frame + audio track). A custom fps adds/removes 258-token frames.
            per_second = s.gemini_video_tokens_per_second
            fps = _video_fps(part)
            if fps is not None:
                per_second += GEMINI_FRAME_TOKENS * (fps - 1.0)
            bd.video += int(math.ceil(duration * max(per_second, 0.0)))
        elif mime.startswith("audio/"):
            duration = _video_duration_from_part(part)
            if duration is None:
                ctx.warn("Audio duration unknown; audio counted as 0.")
                return
            bd.audio += int(math.ceil(duration * s.gemini_audio_tokens_per_second))
        elif mime == "application/pdf":
            ctx.warn("PDF inputs are not counted locally (configure GEMINI_API_KEY); ~258 tokens/page.")
        elif mime.startswith("text/") and inline:
            from ..image import decode_base64

            raw = decode_base64(inline.get("data", "")) or b""
            bd.text += _text(raw.decode("utf-8", errors="ignore"), ctx)
        else:
            ctx.warn(f"Unsupported media type '{mime}' not counted.")
        return

    if "functionCall" in part or "function_call" in part:
        bd.text += _text(to_json_text(part.get("functionCall") or part.get("function_call")), ctx)
    elif "functionResponse" in part or "function_response" in part:
        bd.text += _text(to_json_text(part.get("functionResponse") or part.get("function_response")), ctx)
    elif "executableCode" in part or "codeExecutionResult" in part:
        bd.text += _text(to_json_text(part), ctx)


def _contents(body: Dict[str, Any]) -> List[Any]:
    contents = body.get("contents")
    if isinstance(contents, dict):
        return [contents]
    if isinstance(contents, list):
        return contents
    return []


async def estimate(body: Dict[str, Any], ctx: EstimateContext) -> LocalEstimate:
    model = body.get("model")
    if isinstance(model, str) and model.startswith("models/"):
        model = model[len("models/"):]
    s = ctx.settings
    bd = Breakdown()
    video_seen = [0]

    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, dict):
        for part in sys_inst.get("parts") or []:
            await _part_tokens(part, ctx, bd, video_seen)
    elif isinstance(sys_inst, str):
        bd.text += _text(sys_inst, ctx)

    for content in _contents(body):
        if not isinstance(content, dict):
            continue
        bd.overhead += s.gemini_tokens_per_message
        for part in content.get("parts") or []:
            await _part_tokens(part, ctx, bd, video_seen)

    tools = body.get("tools")
    if tools:
        bd.tools += _text(to_json_text(tools), ctx)

    if ctx.video_duration is not None and video_seen[0] > 1:
        ctx.warn("video_duration was applied to every video part without its own metadata.")

    return LocalEstimate("gemini", model, bd, max_output_tokens(body))
