#!/bin/bash
# Compare the estimator against the real token usage reported by your gateway.
#
# Usage:
#   export GATEWAY_URL=https://your-gateway.example.com   # OpenAI-compatible base URL
#   export GATEWAY_KEY=sk-...                             # your gateway API key
#   ./scripts/compare.sh req.json
#
# req.json is an OpenAI Chat Completions request body. The same JSON is sent
# to the estimator (localhost:8000) and to the gateway, then both input token
# counts are printed side by side.
set -euo pipefail

REQ="${1:?usage: compare.sh <request.json>}"
ESTIMATOR="${ESTIMATOR_URL:-http://localhost:8000}"
: "${GATEWAY_URL:?set GATEWAY_URL to your gateway base URL}"
: "${GATEWAY_KEY:?set GATEWAY_KEY to your gateway API key}"

est=$(curl -sS "$ESTIMATOR/v1/tokens/estimate" -H 'Content-Type: application/json' -d @"$REQ")
real=$(curl -sS "${GATEWAY_URL%/}/v1/chat/completions" \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $GATEWAY_KEY" -d @"$REQ")

python3 - "$est" "$real" <<'PY'
import json, sys
est, real = json.loads(sys.argv[1]), json.loads(sys.argv[2])
if "usage" not in real:
    sys.exit("gateway returned no usage:\n" + json.dumps(real, ensure_ascii=False)[:500])
e = est["input_tokens"]
u = real["usage"]
a = u.get("prompt_tokens", u.get("input_tokens"))
cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
print(f"estimated input : {e}")
print(f"actual input    : {a}   (cached {cached})")
print(f"difference      : {e - a:+d}  ({(e - a) / a * 100:+.1f}%)")
print(f"breakdown       : {est['breakdown']}")
if est.get("warnings"):
    print("warnings        :", *est["warnings"], sep="\n  ")
PY
