#!/bin/bash
# Compare the estimator's Claude count against the real input tokens your
# gateway bills for the same request.
#
# Usage:
#   export GATEWAY_URL=https://your-gateway.example.com   # Anthropic-compatible base URL
#   export GATEWAY_KEY=sk-...                             # your gateway API key
#   ./scripts/compare-claude.sh req.json
#
# req.json is a Claude Messages request body. The same JSON is sent to the
# estimator (localhost:8000, local estimate) and to the gateway's
# POST /v1/messages with max_tokens forced to 1, so each check costs about one
# output token. The real input is usage.input_tokens + cache_read_input_tokens
# + cache_creation_input_tokens, because Anthropic bills cached prompt parts
# separately.
set -euo pipefail

REQ="${1:?usage: compare-claude.sh <request.json>}"
ESTIMATOR="${ESTIMATOR_URL:-http://localhost:8000}"
: "${GATEWAY_URL:?set GATEWAY_URL to your gateway base URL}"
: "${GATEWAY_KEY:?set GATEWAY_KEY to your gateway API key}"

est=$(curl -sS "$ESTIMATOR/v1/tokens/estimate?provider=claude&official=false" \
  -H 'Content-Type: application/json' -d @"$REQ")
body=$(python3 -c 'import json,sys; b=json.load(open(sys.argv[1])); b["max_tokens"]=1; b.pop("stream",None); print(json.dumps(b,ensure_ascii=False))' "$REQ")
real=$(curl -sS "${GATEWAY_URL%/}/v1/messages" \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -H "x-api-key: $GATEWAY_KEY" -H "Authorization: Bearer $GATEWAY_KEY" \
  --data-binary "$body")

python3 - "$est" "$real" <<'PY'
import json, sys
est, real = json.loads(sys.argv[1]), json.loads(sys.argv[2])
if "input_tokens" not in est:
    sys.exit("estimator error:\n" + json.dumps(est, ensure_ascii=False)[:500])
u = real.get("usage")
if not u:
    sys.exit("gateway returned no usage:\n" + json.dumps(real, ensure_ascii=False)[:500])
plain = u.get("input_tokens") or 0
cread = u.get("cache_read_input_tokens") or 0
cwrite = u.get("cache_creation_input_tokens") or 0
a = plain + cread + cwrite
e = est["input_tokens"]
print(f"estimated input : {e}")
print(f"actual input    : {a}   (uncached {plain} + cache read {cread} + cache write {cwrite})")
print(f"difference      : {e - a:+d}  ({(e - a) / a * 100:+.1f}%)" if a else "difference      : n/a")
print(f"breakdown       : {est['breakdown']}")
if est.get("warnings"):
    print("warnings        :", *est["warnings"], sep="\n  ")
PY
