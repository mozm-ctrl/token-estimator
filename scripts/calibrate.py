#!/usr/bin/env python3
"""Calibrate the local Claude text estimate against real token counts.

Two steps, both driven by estimator/testdata/claude_calibration.json:

  measure  Fill in the real input token count for every sample that has none
           (or for all of them with --refresh).
  fit      Fit the per-class coefficients by least squares on relative error
           and print the suggested CLAUDE_* environment variables.

Where the real counts come from (the first one configured wins):

  1. ANTHROPIC_API_KEY  -> official POST /v1/messages/count_tokens
                           (ANTHROPIC_BASE_URL, default https://api.anthropic.com)
  2. GATEWAY_URL + GATEWAY_KEY -> POST {GATEWAY_URL}/v1/messages with
                           max_tokens=1, sampled --samples times; the most common
                           usage value is kept. Costs ~1 output token per call.

Some gateways return wrong count_tokens values (images ignored, for example),
which is why option 2 uses billed /v1/messages usage instead.

Keys are read from the environment only. They are never written to the sample
file or printed.

Usage:
  ./scripts/calibrate.py measure [--refresh] [--model claude-opus-5-5] [--samples 3]
  ./scripts/calibrate.py fit
  ./scripts/calibrate.py all      # measure, then fit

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
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "estimator", "testdata", "claude_calibration.json")

# Must match cjkRanges in estimator/textcount.go.
CJK_RANGES = [
    (0x1100, 0x11FF), (0x2E80, 0x2FDF), (0x3000, 0x303F), (0x3040, 0x30FF),
    (0x3100, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF), (0xFF00, 0xFFEF), (0x20000, 0x2FA1F),
]

# Fitted parameters, in order. The env var names match estimator/settings.go.
PARAMS = [
    ("request", "CLAUDE_TOKENS_PER_REQUEST"),
    ("message", "CLAUDE_TOKENS_PER_MESSAGE"),
    ("cjk", "CLAUDE_CJK_TOKENS_PER_CHAR"),
    ("word", "CLAUDE_WORD_TOKENS_PER_WORD"),
    ("letter", "CLAUDE_LETTER_TOKENS_PER_CHAR"),
    ("digit", "CLAUDE_DIGIT_TOKENS_PER_CHAR"),
    ("symbol", "CLAUDE_SYMBOL_TOKENS_PER_CHAR"),
    ("space", "CLAUDE_SPACE_TOKENS_PER_CHAR"),
    ("newline", "CLAUDE_NEWLINE_TOKENS_PER_CHAR"),
]
INT_PARAMS = {"request", "message"}


def is_cjk(cp):
    return any(lo <= cp <= hi for lo, hi in CJK_RANGES)


def classify(text):
    """Character-class counts; mirrors countClasses in estimator/textcount.go."""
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
                                 headers={"content-type": "application/json",
                                          "anthropic-version": "2023-06-01", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_counter(model, n_samples):
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        source = f"anthropic count_tokens ({model})"

        def count(msgs):
            r = post(base + "/v1/messages/count_tokens",
                     {"model": model, "messages": msgs}, {"x-api-key": key})
            return r["input_tokens"]
        return count, source

    gw, gkey = os.environ.get("GATEWAY_URL", "").strip(), os.environ.get("GATEWAY_KEY", "").strip()
    if gw and gkey:
        host = urllib.parse.urlparse(gw).netloc or gw
        source = f"{host} /v1/messages usage ({model}), mode of {n_samples}"
        url = gw.rstrip("/") + "/v1/messages"

        def one(msgs):
            for attempt in range(4):
                try:
                    r = post(url, {"model": model, "max_tokens": 1, "messages": msgs},
                             {"x-api-key": gkey, "authorization": "Bearer " + gkey})
                    u = r["usage"]
                    return ((u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                            + (u.get("cache_creation_input_tokens") or 0))
                except (OSError, KeyError, ValueError) as e:  # URLError and socket timeouts are OSError
                    err = e
            raise RuntimeError(f"gateway failed 4 times: {err}")

        def count(msgs):
            vals = [one(msgs) for _ in range(n_samples)]
            top, freq = collections.Counter(vals).most_common(1)[0]
            if freq * 2 <= len(vals):
                raise RuntimeError(f"unstable gateway values {vals}; rerun this sample")
            return top
        return count, source

    sys.exit("set ANTHROPIC_API_KEY, or GATEWAY_URL and GATEWAY_KEY, to measure real counts")


def measure(args, doc):
    count, source = make_counter(args.model, args.samples)
    todo = [s for s in doc["samples"] if args.refresh or "tokens" not in s]
    print(f"measuring {len(todo)} samples via {source}", file=sys.stderr)
    today = datetime.date.today().isoformat()
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(count, sample_messages(s)): s for s in todo}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            try:
                s["tokens"] = fut.result()
                s["source"] = f"{source}, {today}"
                print(f"  {s['id']:<16} {s['tokens']}", file=sys.stderr)
            except Exception as e:  # keep going; the sample stays unmeasured
                failed += 1
                print(f"  {s['id']:<16} FAILED: {e}", file=sys.stderr)
    with open(DATA, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    if failed:
        sys.exit(f"{failed} samples failed; rerun measure to retry them")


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


def legacy_predict(s):
    """The estimate before calibration: 3 tokens/message, 1/CJK char, 1 per 4 other chars."""
    msgs = sample_messages(s)
    total = 3 * len(msgs)
    for m in msgs:
        t = m["content"]
        cjk = sum(1 for ch in t if is_cjk(ord(ch)))
        total += math.ceil(cjk + (len(t) - cjk) / 4)
    return total


def mape(pairs):
    return 100 * sum(abs(p - y) / y for p, y in pairs) / len(pairs)


def fit(doc):
    samples = [s for s in doc["samples"] if s.get("tokens")]
    if len(samples) < len(PARAMS):
        sys.exit("not enough measured samples; run measure first")
    X = [features(s) for s in samples]
    y = [s["tokens"] for s in samples]

    # The Go estimator rounds text up per message, adding ~0.5 token each on average;
    # take that out of the target so the fitted weights are not biased upwards.
    yt = [yi - 0.5 * x[1] for x, yi in zip(X, y)]
    w = nnls_relative(X, yt, y)
    # The Go settings for the two overheads are integers: round them and refit the rest.
    fixed = [round(w[0]), round(w[1])]
    rest = nnls_relative([x[2:] for x in X],
                         [yi - fixed[0] * x[0] - fixed[1] * x[1] for x, yi in zip(X, yt)], y)
    w = fixed + [round(v, 4) for v in rest]

    print("Suggested settings:")
    for (name, env), v in zip(PARAMS, w):
        print(f"  {env}={int(v) if name in INT_PARAMS else v}")

    by_cat = collections.defaultdict(list)
    for s, yi in zip(samples, y):
        by_cat[s["category"]].append((legacy_predict(s), predict(w, s), yi))
    print(f"\n{'category':<14}{'n':>3}{'before MAPE':>13}{'after MAPE':>12}")
    allb, alla = [], []
    for cat, rows in by_cat.items():
        b = [(r[0], r[2]) for r in rows]
        a = [(r[1], r[2]) for r in rows]
        allb += b
        alla += a
        print(f"{cat:<14}{len(rows):>3}{mape(b):>12.1f}%{mape(a):>11.1f}%")
    print(f"{'all':<14}{len(allb):>3}{mape(allb):>12.1f}%{mape(alla):>11.1f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["measure", "fit", "all"])
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--samples", type=int, default=3, help="gateway calls per sample (mode is kept)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--refresh", action="store_true", help="re-measure samples that already have tokens")
    args = p.parse_args()

    with open(DATA, encoding="utf-8") as f:
        doc = json.load(f)
    if args.cmd in ("measure", "all"):
        measure(args, doc)
    if args.cmd in ("fit", "all"):
        fit(doc)


if __name__ == "__main__":
    main()
