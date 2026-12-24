#!/usr/bin/env python3
"""Calibrate the local text estimates against real token counts.

Everything is driven by estimator/testdata/calibration.json: a fixed set of
text samples, each with real input token counts per model ("tokens") and
where each count came from ("source").

  measure  Fill in real counts for the given models (only missing ones, or all
           with --refresh).
  fit      Fit per-class coefficients for a Claude or Gemini model by least
           squares on relative error, print the suggested CLAUDE_* / GEMINI_*
           environment variables and the before/after error per category.
  all      measure, then fit.

The provider is taken from the model name (claude-*, gemini-*, anything else
is OpenAI). Where real counts come from, first configured source wins:

  Claude  ANTHROPIC_API_KEY            official POST /v1/messages/count_tokens
                                       (ANTHROPIC_BASE_URL, default api.anthropic.com)
          GATEWAY_URL + GATEWAY_KEY    POST /v1/messages, max_tokens=1, usage.input_tokens
                                       (+ cache read/write)
  Gemini  GEMINI_API_KEY / GOOGLE_API_KEY  official models/{m}:countTokens
                                       (GEMINI_BASE_URL, default generativelanguage.googleapis.com)
          GATEWAY_URL + GATEWAY_KEY    POST /v1/chat/completions, max_tokens=1, usage.prompt_tokens
  OpenAI  GATEWAY_URL + GATEWAY_KEY    POST /v1/chat/completions, max_tokens=1, usage.prompt_tokens

Gateway counts are sampled --samples times; the most common value is kept and
a sample whose values have no majority is rejected. Some gateways' count_tokens
endpoints are wrong (images ignored), which is why billed usage is used.

OpenAI is counted exactly with tiktoken by the Go service, so there is nothing
to fit; its measured counts back a regression test (`go test ./estimator -run
Calibration -v` prints the before/after table for all three providers).

Keys are read from the environment only; they are never written to the sample
file or printed.

Usage:
  ./scripts/calibrate.py measure --model claude-opus-5-5 --model gemini-3.6-flash --model gpt-4o
  ./scripts/calibrate.py fit --model gemini-3.6-flash
  ./scripts/calibrate.py fit --model gemini-3.6-flash --model gemini-3.8-flash   # joint fit

Only the Python standard library is used.
"""

import argparse
import collections
import concurrent.futures
import datetime
import json
import math
import os
import sys
import unicodedata
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "estimator", "testdata", "calibration.json")

# Must match cjkRanges in estimator/textcount.go.
CJK_RANGES = [
    (0x1100, 0x11FF), (0x2E80, 0x2FDF), (0x3000, 0x303F), (0x3040, 0x30FF),
    (0x3100, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF), (0xFF00, 0xFFEF), (0x20000, 0x2FA1F),
]

# Fitted parameters, in order. Env var names (with the provider prefix) match
# estimator/settings.go.
PARAMS = [
    ("request", "TOKENS_PER_REQUEST"),
    ("message", "TOKENS_PER_MESSAGE"),
    ("cjk", "CJK_TOKENS_PER_CHAR"),
    ("word", "WORD_TOKENS_PER_WORD"),
    ("letter", "LETTER_TOKENS_PER_CHAR"),
    ("digit", "DIGIT_TOKENS_PER_CHAR"),
    ("symbol", "SYMBOL_TOKENS_PER_CHAR"),
    ("space", "SPACE_TOKENS_PER_CHAR"),
    ("newline", "NEWLINE_TOKENS_PER_CHAR"),
]
INT_PARAMS = {"request", "message"}

# Old per-provider formula: (tokens per message, tokens per CJK char, other chars per token).
LEGACY = {"claude": (3, 1.0, 4.0), "gemini": (0, 1.0, 4.0)}


def provider_of(model):
    m = model.lower()
    if m.startswith("claude"):
        return "claude"
    if m.startswith("gemini") or m.startswith("models/gemini"):
        return "gemini"
    return "openai"


def is_cjk(cp):
    return any(lo <= cp <= hi for lo, hi in CJK_RANGES)


def classify(text):
    """Character-class counts; mirrors CountCharClasses in estimator/textcount.go."""
    c = collections.Counter()
    in_word = False
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        letter = False
        if is_cjk(cp):
            c["cjk"] += 1
        elif ch in "\n\r":
            c["newline"] += 1
        elif ch.isspace():
            c["space"] += 1
        elif cat.startswith("L"):
            c["letter"] += 1
            letter = True
            if not in_word:
                c["word"] += 1
        elif cat == "Nd":
            c["digit"] += 1
        else:
            c["symbol"] += 1
        in_word = letter
    return c


def sample_messages(s):
    if "messages" in s:
        return s["messages"]
    return [{"role": "user", "content": s["text"]}]


def features(s):
    """Per-sample totals: [requests, messages, then each character class]."""
    msgs = sample_messages(s)
    f = collections.Counter({"request": 1, "message": len(msgs)})
    for m in msgs:
        f.update(classify(m["content"]))
    return [f[name] for name, _ in PARAMS]


def message_features(s):
    """Character-class counts per message (the Go estimator rounds up per message)."""
    return [[classify(m["content"])[name] for name, _ in PARAMS[2:]] for m in sample_messages(s)]


# --------------------------------------------------------------------------- #
# measure
# --------------------------------------------------------------------------- #

def post(url, body, headers, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def retried(fn, tries=4):
    def run(msgs):
        err = None
        for _ in range(tries):
            try:
                return fn(msgs)
            except (OSError, KeyError, ValueError, TypeError) as e:  # URLError/timeouts are OSError
                err = e
        raise RuntimeError(f"failed {tries} times: {err}")
    return run


def majority(fn, n):
    def run(msgs):
        vals = [fn(msgs) for _ in range(n)]
        top, freq = collections.Counter(vals).most_common(1)[0]
        if freq * 2 <= len(vals):
            raise RuntimeError(f"unstable values {vals}; rerun this sample")
        return top
    return run


def gateway():
    gw, key = os.environ.get("GATEWAY_URL", "").strip(), os.environ.get("GATEWAY_KEY", "").strip()
    if not (gw and key):
        return None
    return gw.rstrip("/"), key, urllib.parse.urlparse(gw).netloc or gw


def make_counter(model, n_samples):
    """Return (count(messages) -> int, source description)."""
    prov = provider_of(model)
    gw = gateway()

    if prov == "claude":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if key:
            base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")

            def official(msgs):
                return post(base + "/v1/messages/count_tokens", {"model": model, "messages": msgs},
                            {"x-api-key": key, "anthropic-version": "2023-06-01"})["input_tokens"]
            return retried(official), "anthropic count_tokens"
        if gw:
            url, gkey, host = gw

            def billed(msgs):
                u = post(url + "/v1/messages", {"model": model, "max_tokens": 1, "messages": msgs},
                         {"x-api-key": gkey, "authorization": "Bearer " + gkey,
                          "anthropic-version": "2023-06-01"})["usage"]
                return ((u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                        + (u.get("cache_creation_input_tokens") or 0))
            return majority(retried(billed), n_samples), f"{host} /v1/messages usage, mode of {n_samples}"
        sys.exit("Claude: set ANTHROPIC_API_KEY, or GATEWAY_URL and GATEWAY_KEY")

    if prov == "gemini":
        key = (os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")).strip()
        if key:
            base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")
            name = model if model.startswith("models/") else "models/" + model

            def official(msgs):
                contents = [{"role": "model" if m["role"] == "assistant" else "user",
                             "parts": [{"text": m["content"]}]} for m in msgs]
                return post(f"{base}/v1beta/{name}:countTokens", {"contents": contents},
                            {"x-goog-api-key": key})["totalTokens"]
            return retried(official), "gemini countTokens"

    # Gemini without a key, and OpenAI: OpenAI-compatible chat completions.
    if gw:
        url, gkey, host = gw

        def billed(msgs):
            return post(url + "/v1/chat/completions", {"model": model, "max_tokens": 1, "messages": msgs},
                        {"authorization": "Bearer " + gkey})["usage"]["prompt_tokens"]
        return majority(retried(billed), n_samples), f"{host} /v1/chat/completions usage, mode of {n_samples}"
    sys.exit(f"{model}: set GATEWAY_URL and GATEWAY_KEY" +
             (" (or GEMINI_API_KEY)" if prov == "gemini" else ""))


def save(doc):
    with open(DATA, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")


def measure(args, doc):
    today = datetime.date.today().isoformat()
    failed = 0
    for model in args.model:
        count, source = make_counter(model, args.samples)
        todo = [s for s in doc["samples"] if args.refresh or model not in s.get("tokens", {})]
        print(f"{model}: measuring {len(todo)} samples via {source}", file=sys.stderr)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(count, sample_messages(s)): s for s in todo}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                try:
                    s.setdefault("tokens", {})[model] = fut.result()
                    s.setdefault("source", {})[model] = f"{source}, {today}"
                    print(f"  {s['id']:<16} {s['tokens'][model]}", file=sys.stderr)
                except Exception as e:  # keep going; the sample stays unmeasured
                    failed += 1
                    print(f"  {s['id']:<16} FAILED: {e}", file=sys.stderr)
        save(doc)  # keep progress even if a later model fails
    if failed:
        sys.exit(f"{failed} measurements failed; rerun measure to retry them")


# --------------------------------------------------------------------------- #
# fit
# --------------------------------------------------------------------------- #

def solve(a, b):
    """Solve a small dense linear system (Gaussian elimination, partial pivoting)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                k = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= k * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def nnls_relative(X, y, scale, ridge=1e-6):
    """Non-negative least squares on relative error: min sum(((Xw - y) / scale)^2), w >= 0.

    Simple active-set loop: solve on the free set, pin negative weights to 0, repeat.
    """
    n = len(X[0])
    free = set(range(n))
    rows = [[v / sc for v in x] for x, sc in zip(X, scale)]
    rhs = [yi / sc for yi, sc in zip(y, scale)]
    while True:
        idx = sorted(free)
        a = [[sum(r[i] * r[j] for r in rows) + (ridge if i == j else 0) for j in idx] for i in idx]
        b = [sum(r[i] * t for r, t in zip(rows, rhs)) for i in idx]
        sol = solve(a, b) or [0.0] * len(idx)
        w = [0.0] * n
        for i, v in zip(idx, sol):
            w[i] = v
        neg = [i for i in idx if w[i] < 0]
        if not neg:
            return w
        free -= {min(neg, key=lambda i: w[i])}


def predict(w, s):
    """Same arithmetic as the Go estimator: integer overheads + ceil(text) per message."""
    per_msg = message_features(s)
    total = w[0] + w[1] * len(per_msg)
    for mf in per_msg:
        total += math.ceil(sum(wi * xi for wi, xi in zip(w[2:], mf)))
    return total


def legacy_predict(s, prov):
    """The estimate before calibration."""
    per_msg, cjk_rate, other_per = LEGACY[prov]
    msgs = sample_messages(s)
    total = per_msg * len(msgs)
    for m in msgs:
        t = m["content"]
        cjk = sum(1 for ch in t if is_cjk(ord(ch)))
        total += math.ceil(cjk * cjk_rate + (len(t) - cjk) / other_per)
    return total


def mape(pairs):
    return 100 * sum(abs(p - y) / y for p, y in pairs) / len(pairs)


def fit(args, doc):
    provs = {provider_of(m) for m in args.model}
    if len(provs) != 1 or provs & {"openai"}:
        sys.exit("fit takes one or more models of the same provider (claude or gemini); "
                 "OpenAI is exact and needs no fit")
    prov = provs.pop()
    prefix = prov.upper() + "_"

    rows = [(s, s["tokens"][m]) for m in args.model for s in doc["samples"]
            if s.get("tokens", {}).get(m)]
    if len(rows) < len(PARAMS):
        sys.exit("not enough measured samples; run measure first")
    X = [features(s) for s, _ in rows]
    y = [t for _, t in rows]

    # The Go estimator rounds text up per message, adding ~0.5 token each on average;
    # take that out of the target so the fitted weights are not biased upwards.
    yt = [yi - 0.5 * x[1] for x, yi in zip(X, y)]
    w = nnls_relative(X, yt, y)
    # The Go settings for the two overheads are integers: round them and refit the rest.
    fixed = [round(w[0]), round(w[1])]
    rest = nnls_relative([x[2:] for x in X],
                         [yi - fixed[0] * x[0] - fixed[1] * x[1] for x, yi in zip(X, yt)], y)
    w = fixed + [round(v, 4) for v in rest]

    print(f"Suggested settings ({', '.join(args.model)}):")
    for (name, env), v in zip(PARAMS, w):
        print(f"  {prefix}{env}={int(v) if name in INT_PARAMS else v}")

    for m in args.model:
        by_cat = collections.defaultdict(list)
        for s in doc["samples"]:
            yi = s.get("tokens", {}).get(m)
            if yi:
                by_cat[s["category"]].append((legacy_predict(s, prov), predict(w, s), yi))
        print(f"\n{m}\n{'category':<14}{'n':>3}{'before MAPE':>13}{'after MAPE':>12}")
        allb, alla = [], []
        for cat, r in by_cat.items():
            b = [(x[0], x[2]) for x in r]
            a = [(x[1], x[2]) for x in r]
            allb += b
            alla += a
            print(f"{cat:<14}{len(r):>3}{mape(b):>12.1f}%{mape(a):>11.1f}%")
        print(f"{'all':<14}{len(allb):>3}{mape(allb):>12.1f}%{mape(alla):>11.1f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["measure", "fit", "all"])
    p.add_argument("--model", action="append", help="repeatable; default claude-opus-5-5")
    p.add_argument("--samples", type=int, default=3, help="gateway calls per sample (mode is kept)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--refresh", action="store_true", help="re-measure counts that already exist")
    args = p.parse_args()
    args.model = args.model or ["claude-opus-5-5"]

    with open(DATA, encoding="utf-8") as f:
        doc = json.load(f)
    if args.cmd in ("measure", "all"):
        measure(args, doc)
    if args.cmd in ("fit", "all"):
        fit(args, doc)


if __name__ == "__main__":
    main()
