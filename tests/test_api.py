import io

import pytest
import tiktoken
from fastapi.testclient import TestClient
from PIL import Image

from token_estimator.detect import detect_provider
from token_estimator.image import (
    claude_image_tokens,
    gemini_image_tokens,
    image_size_from_bytes,
    openai_image_tokens,
)
from token_estimator.main import app

from .conftest import make_jpeg_bytes, make_png_b64


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def post(client, body, **params):
    r = client.post("/v1/tokens/estimate", json=body, params=params)
    assert r.status_code == 200, r.text
    return r.json()


# --------------------------------------------------------------------------- #
# Reference implementation from the OpenAI cookbook ("How to count tokens with tiktoken").
# --------------------------------------------------------------------------- #
def cookbook_num_tokens(messages, model):
    enc = tiktoken.encoding_for_model(model) if model != "gpt-4o-mini" else tiktoken.get_encoding("o200k_base")
    tokens_per_message, tokens_per_name = 3, 1
    n = 0
    for m in messages:
        n += tokens_per_message
        for k, v in m.items():
            n += len(enc.encode(v))
            if k == "name":
                n += tokens_per_name
    return n + 3


# --------------------------------------------------------------------------- #
# Health / detection
# --------------------------------------------------------------------------- #
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["official_api"] == {"claude": False, "gemini": False}


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"contents": [{"parts": [{"text": "hi"}]}]}, "gemini"),
        ({"model": "x", "system": "s", "messages": [{"role": "user", "content": "hi"}]}, "claude"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "u"}}]}]},
            "claude",
        ),
        ({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]}, "openai"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}]}, "openai"),
        ({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "你好"}]}, "openai"),
    ],
)
def test_detect(body, expected):
    assert detect_provider(body) == expected


def test_provider_override(client):
    body = {"model": "x", "messages": [{"role": "user", "content": "hello"}]}
    assert post(client, body, provider="claude")["provider"] == "claude"
    r = client.post("/v1/tokens/estimate", json=body, params={"provider": "nope"})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
def test_openai_issue_example(client):
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "你好"}], "temperature": 0.7}
    out = post(client, body)
    assert out["provider"] == "openai"
    assert out["model"] == "gpt-4o-mini"
    assert out["method"] == "local_estimate"
    assert out["input_tokens"] == cookbook_num_tokens(body["messages"], "gpt-4o-mini") == 8
    assert out["breakdown"]["text"] == 1
    assert out["max_output_tokens"] is None


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-4o-mini", "gpt-4", "gpt-3.5-turbo"])
def test_openai_text_matches_tiktoken(client, model):
    messages = [
        {"role": "system", "content": "You are a helpful assistant. 请用中文回答。"},
        {"role": "user", "name": "alice", "content": "What's the capital of France? 顺便讲个笑话。"},
        {"role": "assistant", "content": "Paris. 🥖"},
        {"role": "user", "content": "Thanks!"},
    ]
    out = post(client, {"model": model, "messages": messages, "max_tokens": 256})
    assert out["input_tokens"] == cookbook_num_tokens(messages, model)
    assert out["max_output_tokens"] == 256


def test_openai_text_and_image(client):
    img = make_png_b64(1024, 1024)
    body = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}", "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}", "detail": "low"}},
                ],
            }
        ],
        "max_completion_tokens": 100,
    }
    out = post(client, body)
    # 1024x1024 -> 768x768 -> 2x2 tiles -> 85 + 4*170 = 765; low = 85
    assert out["breakdown"]["image"] == 765 + 85
    assert out["breakdown"]["text"] == len(tiktoken.get_encoding("o200k_base").encode("What is in this image?"))
    assert out["max_output_tokens"] == 100


def test_openai_tools_counted(client):
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    base = post(client, {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    with_tools = post(client, {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "tools": tools})
    assert with_tools["breakdown"]["tools"] > 0
    assert with_tools["input_tokens"] == base["input_tokens"] + with_tools["breakdown"]["tools"]


def test_openai_image_formula():
    # Examples from OpenAI's vision pricing docs.
    assert openai_image_tokens((2048, 4096), "high", "gpt-4o") == 1105  # 768x1536 -> 2x3 tiles
    assert openai_image_tokens((4096, 8192), "low", "gpt-4o") == 85
    assert openai_image_tokens((1024, 1024), "high", "gpt-4o-mini") == 2833 + 4 * 5667
    assert openai_image_tokens((1024, 1024), "low", "gpt-4o-mini") == 2833
    # patch-based models: 1024x1024 -> 32*32 patches = 1024 * 1.62
    assert openai_image_tokens((1024, 1024), "high", "gpt-4.1-mini") == 1659


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #
def test_claude_text(client):
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": "You are concise.",
        "messages": [{"role": "user", "content": "你好，世界"}],
    }
    out = post(client, body)
    assert out["provider"] == "claude"
    assert out["method"] == "local_estimate"
    # "You are concise." = 16 chars / 4 = 4 ; "你好，世界" = 5 CJK chars
    assert out["breakdown"]["text"] == 4 + 5
    assert out["breakdown"]["overhead"] == 3
    assert out["input_tokens"] == 12
    assert out["max_output_tokens"] == 1024


def test_claude_text_and_image(client):
    img = make_png_b64(1000, 1000)
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
                    {"type": "text", "text": "Describe this image"},
                ],
            }
        ],
    }
    out = post(client, body)
    assert out["provider"] == "claude"
    assert out["breakdown"]["image"] == 1334  # ceil(1000*1000/750)
    assert out["breakdown"]["text"] == 5  # 19 chars / 4


def test_claude_tools_and_coefficients(client, monkeypatch):
    monkeypatch.setenv("CLAUDE_OTHER_CHARS_PER_TOKEN", "2")
    body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "abcd"}],
        "tools": [{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
    }
    out = post(client, body)
    assert out["breakdown"]["text"] == 2
    assert out["breakdown"]["tools"] > 0
    assert out["breakdown"]["overhead"] == 3 + 346


def test_claude_image_formula():
    assert claude_image_tokens((200, 200)) == 54
    assert claude_image_tokens((1092, 1092)) == 1590
    assert claude_image_tokens((4000, 3000)) <= 1600
    assert claude_image_tokens((1568, 100)) == 210


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
def test_gemini_text(client):
    body = {
        "model": "gemini-2.5-flash",
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "contents": [{"role": "user", "parts": [{"text": "你好"}]}],
        "generationConfig": {"maxOutputTokens": 200},
    }
    out = post(client, body)
    assert out["provider"] == "gemini"
    assert out["breakdown"]["text"] == 3 + 2  # ceil(9/4)=3, 2 CJK
    assert out["input_tokens"] == 5
    assert out["max_output_tokens"] == 200


def test_gemini_text_and_image(client):
    small = make_png_b64(300, 300)
    big = make_png_b64(1600, 900)
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Compare"},
                    {"inline_data": {"mime_type": "image/png", "data": small}},
                    {"inlineData": {"mimeType": "image/png", "data": big}},
                ],
            }
        ]
    }
    out = post(client, body)
    # small: 258 ; big: ceil(1600/768)=3 x ceil(900/768)=2 -> 6 tiles -> 1548
    assert out["breakdown"]["image"] == 258 + 1548


def test_gemini_video_from_metadata(client):
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "fileData": {"mimeType": "video/mp4", "fileUri": "gs://bucket/v.mp4"},
                        "videoMetadata": {"startOffset": "10s", "endOffset": "70s"},
                    },
                    {"text": "Summarize"},
                ]
            }
        ]
    }
    out = post(client, body)
    assert out["breakdown"]["video"] == 60 * 263
    assert "warnings" not in out


def test_gemini_video_without_duration(client):
    body = {"contents": [{"parts": [{"fileData": {"mimeType": "video/mp4", "fileUri": "gs://b/v.mp4"}}]}]}
    out = post(client, body)
    assert out["breakdown"]["video"] == 0
    assert any("video_duration" in w for w in out["warnings"])

    out = post(client, body, video_duration=10)
    assert out["breakdown"]["video"] == 2630
    assert "warnings" not in out


def test_gemini_image_formula():
    assert gemini_image_tokens((384, 384)) == 258
    assert gemini_image_tokens((385, 100)) == 258
    assert gemini_image_tokens((1536, 1536)) == 4 * 258


# --------------------------------------------------------------------------- #
# Image header parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF", "WEBP", "BMP"])
def test_image_header(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (123, 45)).save(buf, format=fmt)
    assert image_size_from_bytes(buf.getvalue()) == (123, 45)


def test_jpeg_helper():
    assert image_size_from_bytes(make_jpeg_bytes(640, 480)) == (640, 480)
