"""Official API path + URL image fetching, using httpx.MockTransport (no network)."""
import asyncio

import httpx

from token_estimator.config import get_settings
from token_estimator.estimator import estimate_tokens

from .conftest import make_jpeg_bytes


def run(coro):
    return asyncio.run(coro)


CLAUDE_BODY = {"model": "claude-sonnet-4-5", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
GEMINI_BODY = {"model": "gemini-2.5-flash", "contents": [{"parts": [{"text": "hi"}]}]}


def test_claude_official(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["key"] = req.headers.get("x-api-key")
        return httpx.Response(200, json={"input_tokens": 42})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await estimate_tokens(CLAUDE_BODY, provider="claude", settings=get_settings(), http=c)

    out = run(go())
    assert out["method"] == "official_api"
    assert out["input_tokens"] == 42
    assert "local_estimate" in out
    assert seen["url"].endswith("/v1/messages/count_tokens")
    assert seen["key"] == "k"


def test_gemini_official(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g")

    def handler(req: httpx.Request):
        assert req.url.path == "/v1beta/models/gemini-2.5-flash:countTokens"
        return httpx.Response(200, json={"totalTokens": 7})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await estimate_tokens(GEMINI_BODY, settings=get_settings(), http=c)

    out = run(go())
    assert out["method"] == "official_api"
    assert out["input_tokens"] == 7


def test_official_failure_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")

    def handler(req):
        return httpx.Response(500, text="boom")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await estimate_tokens(CLAUDE_BODY, provider="claude", settings=get_settings(), http=c)

    out = run(go())
    assert out["method"] == "local_estimate"
    assert any("fell back" in w for w in out["warnings"])


def test_openai_image_url_fetch():
    jpeg = make_jpeg_bytes(512, 512)

    def handler(req):
        return httpx.Response(200, content=jpeg, headers={"content-type": "image/jpeg"})

    body = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.jpg"}}]}],
    }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await estimate_tokens(body, settings=get_settings(), http=c)

    out = run(go())
    assert out["breakdown"]["image"] == 85 + 170  # one 512 tile


def test_image_url_failure_warns():
    def handler(req):
        return httpx.Response(404)

    body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://x/y"}}]}],
    }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await estimate_tokens(body, settings=get_settings(), http=c)

    out = run(go())
    assert out["breakdown"]["image"] == 1600
    assert out["warnings"]
