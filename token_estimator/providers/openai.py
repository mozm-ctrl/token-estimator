"""OpenAI Chat Completions request -> local token count (tiktoken)."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

import tiktoken

from ..image import openai_image_tokens, fetch_image_size, parse_data_url, size_from_base64
from ..models import Breakdown, EstimateContext, LocalEstimate
from ..textcount import to_json_text

# Audio input: OpenAI bills roughly 10 tokens per second for gpt-4o audio input.
_AUDIO_TOKENS_PER_SECOND = 10


def encoding_name_for(model: Optional[str]) -> str:
    name = (model or "").lower()
    if name.startswith(("gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "chatgpt-4o", "o1", "o3", "o4", "gpt-oss")):
        return "o200k_base"
    return "cl100k_base"


@lru_cache(maxsize=4)
def _encoding(name: str):
    return tiktoken.get_encoding(name)


def count_text(text: str, model: Optional[str]) -> int:
    if not text:
        return 0
    return len(_encoding(encoding_name_for(model)).encode(text, disallowed_special=()))


def max_output_tokens(body: Dict[str, Any]) -> Optional[int]:
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        v = body.get(key)
        if isinstance(v, int):
            return v
    return None


async def _image_part_tokens(part: Dict[str, Any], model: Optional[str], ctx: EstimateContext) -> int:
    image_url = part.get("image_url")
    if isinstance(image_url, str):
        url, detail = image_url, "auto"
    elif isinstance(image_url, dict):
        url, detail = image_url.get("url", ""), image_url.get("detail") or "auto"
    else:
        return 0
    size = None
    data_url = parse_data_url(url)
    if data_url is not None:
        size = size_from_base64(data_url[1])
        if size is None:
            ctx.warn("Could not parse base64 image header; assumed 1024x1024.")
    elif detail != "low":
        size = await fetch_image_size(url, ctx)
        if size is None:
            ctx.warn("Image size unknown; assumed 1024x1024.")
    return openai_image_tokens(size, detail, model)


async def _content_tokens(content: Any, model: Optional[str], ctx: EstimateContext, bd: Breakdown) -> None:
    if content is None:
        return
    if isinstance(content, str):
        bd.text += count_text(content, model)
        return
    if not isinstance(content, list):
        bd.text += count_text(to_json_text(content), model)
        return
    for part in content:
        if isinstance(part, str):
            bd.text += count_text(part, model)
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("text", "input_text", "output_text", "refusal"):
            bd.text += count_text(part.get("text") or part.get("refusal") or "", model)
        elif ptype in ("image_url", "input_image"):
            if ptype == "input_image" and "image_url" not in part:
                part = {"image_url": {"url": part.get("url", ""), "detail": part.get("detail", "auto")}}
            bd.image += await _image_part_tokens(part, model, ctx)
        elif ptype == "input_audio":
            audio = part.get("input_audio") or {}
            dur = audio.get("duration") or audio.get("duration_seconds")
            if isinstance(dur, (int, float)):
                bd.audio += int(round(dur * _AUDIO_TOKENS_PER_SECOND))
            else:
                ctx.warn("OpenAI input_audio without duration is not counted.")
        elif ptype == "file":
            ctx.warn("OpenAI file inputs (PDF etc.) are not counted locally.")
        else:
            bd.text += count_text(to_json_text(part), model)


async def estimate(body: Dict[str, Any], ctx: EstimateContext) -> LocalEstimate:
    model = body.get("model")
    s = ctx.settings
    bd = Breakdown()

    messages: List[Any] = body.get("messages") or []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        bd.overhead += s.openai_tokens_per_message
        for key, value in msg.items():
            if key == "content":
                await _content_tokens(value, model, ctx, bd)
            elif key == "tool_calls" and isinstance(value, list):
                for call in value:
                    fn = (call or {}).get("function") or {}
                    bd.text += count_text(fn.get("name", ""), model)
                    bd.text += count_text(fn.get("arguments", "") or "", model)
            elif key == "function_call" and isinstance(value, dict):
                bd.text += count_text(value.get("name", ""), model)
                bd.text += count_text(value.get("arguments", "") or "", model)
            elif isinstance(value, str):
                # role, name, tool_call_id ... are tokenized like in the OpenAI cookbook.
                bd.overhead += count_text(value, model)
                if key == "name":
                    bd.overhead += 1
    if messages:
        bd.overhead += s.openai_reply_priming

    for key in ("tools", "functions"):
        defs = body.get(key)
        if defs:
            bd.tools += count_text(to_json_text(defs), model)

    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        bd.tools += count_text(to_json_text(rf.get("json_schema")), model)

    return LocalEstimate("openai", model, bd, max_output_tokens(body))
