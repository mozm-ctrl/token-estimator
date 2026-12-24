#!/usr/bin/env python3
"""Send a batch of requests to the estimator AND the gateway, print both counts.

Each case is sent twice with the same body:
  - to the estimator (local estimate, official APIs off);
  - to the gateway with max_tokens=1, so it shows up in the gateway log as a
    request with 1 output token, at the time printed in the first column.

Claude models go to the gateway's /v1/messages (real input = input_tokens +
cache_read_input_tokens + cache_creation_input_tokens); every other model goes
to /v1/chat/completions (usage.prompt_tokens).

Usage:
  export GATEWAY_URL=https://your-gateway.example.com GATEWAY_KEY=sk-...
  ./scripts/compare-batch.py                         # built-in text + image cases
  ./scripts/compare-batch.py --video clip.mp4        # add a video for Gemini models
  ./scripts/compare-batch.py --models claude-opus-5-5,gemini-3.6-flash

The estimator must be running (ESTIMATOR_URL, default http://localhost:8000).
Keys are read from the environment only and never printed. Standard library only.
"""

import argparse
import base64
import datetime
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib

TEXTS = [
    ("中文短句", "今天是星期几？"),
    ("中文长段", "人工智能正在深刻地改变着我们的生活方式。从智能手机上的语音助手，到自动驾驶汽车，再到医疗诊断系统，"
              "人工智能技术已经渗透到社会的方方面面。然而，随着技术的快速发展，人们也开始关注其带来的伦理问题。"),
    ("英文", "Distributed systems are hard because components fail independently. A network partition can make "
            "one node believe another is down while it is in fact still serving requests."),
    ("JSON", json.dumps({"date": "2026-12-23", "weekday": "Wednesday", "timezone": "Asia/Shanghai",
                         "utc_offset": "+08:00", "unix": 1797984000}, indent=2)),
    ("代码", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"),
]
DEFAULT_MODELS = ["claude-opus-5-5", "gemini-3.6-flash", "gpt-4o"]


def png(w, h):
    """A small gradient PNG (RGB, no external libraries)."""
    raw = b"".join(b"\x00" + bytes(v for x in range(w) for v in ((x * 7 + y * 3) & 255, x & 255, y & 255))
                   for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def post(url, body, headers, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except ValueError:
            return {"error": {"message": f"HTTP {e.code}"}}


def media_part(model, mime, data):
    url = f"data:{mime};base64," + base64.b64encode(data).decode()
    if model.startswith("claude"):
        if not mime.startswith("image/"):
            return None  # Claude does not take video
        return {"type": "image", "source": {"type": "base64", "media_type": mime,
                                            "data": base64.b64encode(data).decode()}}
    return {"type": "image_url", "image_url": {"url": url}}


def real_tokens(model, body, gw, key):
    if model.startswith("claude"):
        r = post(gw + "/v1/messages", body, {"x-api-key": key, "authorization": "Bearer " + key,
                                             "anthropic-version": "2023-06-01"})
        u = r.get("usage")
        if not u:
            return None, json.dumps(r.get("error", r), ensure_ascii=False)[:120]
        return ((u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                + (u.get("cache_creation_input_tokens") or 0)), None
    r = post(gw + "/v1/chat/completions", body, {"authorization": "Bearer " + key})
    u = r.get("usage")
    if not u:
        return None, json.dumps(r.get("error", r), ensure_ascii=False)[:120]
    return u.get("prompt_tokens"), None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--video", help="MP4 file to add as a case for non-Claude models")
    p.add_argument("--image", help="image file to use instead of the generated 800x600 PNG")
    args = p.parse_args()

    gw, key = os.environ.get("GATEWAY_URL", "").rstrip("/"), os.environ.get("GATEWAY_KEY", "").strip()
    if not gw or not key:
        sys.exit("set GATEWAY_URL and GATEWAY_KEY")
    est_url = os.environ.get("ESTIMATOR_URL", "http://localhost:8000").rstrip("/") + \
        "/v1/tokens/estimate?official=false"

    media = []
    if args.image:
        ext = args.image.lower().rsplit(".", 1)[-1]
        media.append(("图片", "image/" + ("jpeg" if ext in ("jpg", "jpeg") else ext), open(args.image, "rb").read()))
    else:
        media.append(("图片 800x600", "image/png", png(800, 600)))
    if args.video:
        media.append(("视频 " + os.path.basename(args.video), "video/mp4", open(args.video, "rb").read()))

    print(f"{'时间':<9}{'模型':<22}{'内容':<26}{'估算':>7}{'网关实际':>9}{'差':>8}")
    errs = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        cases = [(name, text) for name, text in TEXTS]
        cases += [(name, (mime, data)) for name, mime, data in media]
        for name, content in cases:
            if isinstance(content, str):
                msg_content = content
            else:
                part = media_part(model, *content)
                if part is None:
                    continue
                msg_content = [part, {"type": "text", "text": "描述一下"}]
            body = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": msg_content}]}
            est = post(est_url, body, {})
            if "input_tokens" not in est:
                sys.exit("estimator error (is it running?): " + json.dumps(est, ensure_ascii=False)[:200])
            t = datetime.datetime.now().strftime("%H:%M:%S")
            real, err = real_tokens(model, body, gw, key)
            e = est["input_tokens"]
            if real is None:
                errs.append(f"{model} {name}: {err}")
                print(f"{t:<9}{model:<22}{name:<26}{e:>7}{'失败':>9}")
                continue
            diff = f"{(e - real) / real * 100:+.1f}%" if real else "-"
            print(f"{t:<9}{model:<22}{name:<26}{e:>7}{real:>9}{diff:>8}", flush=True)
    for x in errs:
        print("  " + x)


if __name__ == "__main__":
    main()
