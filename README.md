# token-estimator

A small Go HTTP service (standard library `net/http`, single static binary). You send it a native OpenAI, Claude (Anthropic) or Gemini request body, and it returns an estimate of how many **input tokens** that request will use.

```
request JSON → detect provider → split content (text / image / video) → count each part → total
```

## Quick start

Requires Go 1.22 or later.

```bash
go build -o token-estimator ./cmd/token-estimator
./token-estimator                 # listens on :8000
./token-estimator -addr :9000     # or set ADDR / PORT
```

Or run it without building first:

```bash
go run ./cmd/token-estimator
```

The service needs no API keys. Without them, every count is a local estimate. The tiktoken vocabularies (`o200k_base`, `cl100k_base`) are embedded in the binary (gzip-compressed), so OpenAI counting also works without internet access. Each vocabulary is decompressed the first time an OpenAI request needs it.

Footprint (darwin-arm64, `CGO_ENABLED=0 go build -trimpath`): 11.5 MB binary, or 8.4 MB with `-ldflags="-s -w"`. About 11.5 MB RSS when idle; about 25 MB after both vocabularies have been loaded.

Run the tests:

```bash
go test ./...
```

`estimator/testdata/golden.json` holds request bodies and the exact responses of the original Python implementation. The Go code must reproduce them exactly.

### Use as a Go library

```go
import "token-estimator/estimator"

res, err := estimator.EstimateJSON(ctx, requestJSON, estimator.Options{UseOfficial: true})
// res.InputTokens, res.Breakdown, res.Method, res.Warnings
```

### Project layout

| Path | Contents |
|---|---|
| `cmd/token-estimator` | `main` — HTTP server entry point |
| `server` | HTTP handlers (`/health`, `/v1/tokens/estimate`) |
| `estimator` | Detection, per-provider estimators, image parsing, official API calls |
| `tokenizer` | Low-memory tiktoken (`o200k_base` / `cl100k_base`) used for OpenAI counts |

## API

### `POST /v1/tokens/estimate`

The request body is the provider's native request JSON, unchanged.

| Query param | Meaning |
|---|---|
| `provider` | `openai` \| `claude` \| `gemini`. Skips auto-detection. |
| `video_duration` | Video length in seconds. Used when the request has no video metadata. Overrides a `video_duration` field in the body. |
| `official` | `false` forces local estimation even if API keys are set. Default `true`. |

Response:

```json
{
  "provider": "openai",
  "model": "gpt-4o-mini",
  "input_tokens": 8,
  "breakdown": {"text": 1, "image": 0, "video": 0, "audio": 0, "tools": 0, "overhead": 7},
  "max_output_tokens": null,
  "method": "local_estimate"
}
```

- `method` is `local_estimate` or `official_api`. When the official API is used, the response also includes `local_estimate`, so you can compare the two numbers.
- `breakdown.overhead` covers per-message framing and role tokens. For Claude it also covers the hidden tool-use system prompt.
- `max_output_tokens` is copied from `max_tokens`, `max_completion_tokens` or `generationConfig.maxOutputTokens`. The service does not estimate output tokens.
- `warnings` is present only when part of the request could not be counted exactly. Examples: an image URL that failed to download, a video with an unknown duration, or a video part in an OpenAI or Claude request (those platforms do not accept video, so it is not counted).

Errors return `{"detail": "..."}`. Invalid JSON, a body that is not an object, a bad query value, or an invalid body `video_duration` returns 422. An unknown `provider` returns 400. A body with nothing to count — no `messages` array, Claude `system`, or Gemini `contents` / `systemInstruction` — returns 400 instead of `input_tokens: 0`. A body larger than `MAX_BODY_BYTES` returns 413.

### `GET /health`

Returns `{"status":"ok", "official_api": {"claude": bool, "gemini": bool}}`.

## Examples

**OpenAI**

```bash
curl -s localhost:8000/v1/tokens/estimate -H 'Content-Type: application/json' -d '{
  "model": "gpt-4o-mini",
  "messages": [{"role": "user", "content": "你好"}],
  "temperature": 0.7
}'
# {"provider":"openai","model":"gpt-4o-mini","input_tokens":8,"breakdown":{"text":1,"image":0,"video":0,"audio":0,"tools":0,"overhead":7},"max_output_tokens":null,"method":"local_estimate"}
```

With an image:

```bash
curl -s localhost:8000/v1/tokens/estimate -H 'Content-Type: application/json' -d '{
  "model": "gpt-4o",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this image?"},
    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg", "detail": "high"}}
  ]}]
}'
```

**Claude**

```bash
curl -s localhost:8000/v1/tokens/estimate -H 'Content-Type: application/json' -d '{
  "model": "claude-sonnet-4-5",
  "max_tokens": 1024,
  "system": "You are concise.",
  "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "<base64>"}},
    {"type": "text", "text": "Describe this image"}
  ]}]
}'
```

**Gemini** (with video)

```bash
curl -s 'localhost:8000/v1/tokens/estimate' -H 'Content-Type: application/json' -d '{
  "model": "gemini-2.5-flash",
  "contents": [{"role": "user", "parts": [
    {"text": "Summarize this video"},
    {"fileData": {"mimeType": "video/mp4", "fileUri": "gs://bucket/clip.mp4"},
     "videoMetadata": {"startOffset": "0s", "endOffset": "60s"}}
  ]}],
  "generationConfig": {"maxOutputTokens": 500}
}'
```

If the request has no `videoMetadata`, add `?video_duration=60`, or put `"video_duration": 60` at the top level of the body.

## Checking accuracy against a real gateway

`scripts/compare.sh` sends the same OpenAI-format request to the estimator and to an OpenAI-compatible gateway. It then prints the estimate next to the gateway's real `usage.prompt_tokens`:

```bash
export GATEWAY_URL=https://your-gateway.example.com
export GATEWAY_KEY=sk-...
./scripts/compare.sh req.json
# estimated input : 25
# actual input    : 25   (cached 0)
# difference      : +0  (+0.0%)
```

For Claude-format requests, `scripts/compare-claude.sh` does the same against an Anthropic-compatible gateway (`POST /v1/messages`). It forces `max_tokens` to 1, so each check costs about one output token. The actual input it prints is `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`, because gateways often show only the uncached part as "input":

```bash
./scripts/compare-claude.sh claude-req.json
# estimated input : 13
# actual input    : 15   (uncached 3 + cache read 10 + cache write 2)
# difference      : -2  (-13.3%)
```

The Claude estimate is local (`official=false`), so the difference shows how far the character-based approximation is from the real count.

## Calibrating Claude

`estimator/testdata/claude_calibration.json` holds 53 samples: short and long Chinese, short and long English, mixed Chinese/English, pretty-printed and single-line JSON, code, and multi-turn conversations. Each sample records its real input token count and where that count came from. `TestClaudeCalibrationAccuracy` computes the mean absolute percentage error for the old and the current settings. It fails if the overall error goes above 15%, or if any category goes above 20%.

`scripts/calibrate.py` (Python 3, standard library only) measures the real counts and refits the coefficients:

```bash
# Official count_tokens (preferred)
export ANTHROPIC_API_KEY=sk-ant-...
# …or an Anthropic-compatible gateway: billed /v1/messages usage, max_tokens=1,
# 3 calls per sample, most common value kept
export GATEWAY_URL=https://your-gateway.example.com GATEWAY_KEY=sk-...

./scripts/calibrate.py measure --refresh --model claude-opus-5-5
./scripts/calibrate.py fit      # prints suggested CLAUDE_* values and before/after error
```

Keys are read only from the environment. They are never written to the sample file. The current defaults were measured through a gateway's `/v1/messages` usage, because no official key was available. That gateway's `count_tokens` is not reliable: it ignores images, for example. Repeated calls returned the same value for every sample. After a model update, rerun the two commands and copy the printed values into `estimator/settings.go`.

## Provider detection

A body must contain a `messages` array, a Claude `system`, or Gemini `contents` / `systemInstruction`; otherwise the service returns 400. Then these rules are checked in order. The first match wins.

| Signal | Provider |
|---|---|
| `contents[].parts` (or `systemInstruction` / `generationConfig`) | Gemini |
| `messages` + top-level `system`, or Claude-only blocks (`{"type":"image","source":…}`, `tool_use`, `tool_result`), or tools with `input_schema` | Claude |
| None of the above, and `model` starts with `claude` / `gemini` | that provider |
| Everything else (`image_url`, `role: system`, …) | OpenAI |

## How each provider is estimated

**OpenAI** uses tiktoken locally. The `tokenizer` package is its own loader: only `o200k_base` and `cl100k_base` are embedded, gzip-compressed (about 1.4 MB in total), and each is decompressed on first use behind a `sync.Once`. It keeps one compact copy of each vocabulary plus a hash index (about 6 MB of heap for both, versus about 34 MB for tiktoken-go). Its token IDs are tested against tiktoken-go, which is a test-only dependency, on fixed samples and 4000 random strings. The service never calls an OpenAI API.
- Text: gpt-4o, gpt-4.1, gpt-4.5, gpt-5 and o-series models use `o200k_base`. All other models use `cl100k_base`. Each message adds 3 tokens, and the reply primer adds 3 more. Role and name strings are tokenized, and a `name` field adds 1 token. These rules match the OpenAI cookbook.
- Video parts (`video_url`, `input_video`) are not counted, because OpenAI does not accept video input. A warning is returned.
- Images:
  - `low` detail costs a fixed base amount.
  - `high` and `auto` detail: the image is scaled to fit within 2048×2048, then its short side is scaled down to 768 px. The result is split into 512 px tiles, and the cost is `base + tile × tiles`.
  - Per-model costs:

    | Model | base | per tile |
    |---|---|---|
    | gpt-4o, gpt-4.1 | 85 | 170 |
    | gpt-4o-mini | 2833 | 5667 |
    | o1, o3 | 75 | 150 |
    | gpt-5 | 70 | 140 |

  - gpt-4.1-mini, gpt-4.1-nano, gpt-5-mini, gpt-5-nano and o4-mini count 32 px patches instead (at most 1536), multiplied by a per-model factor.
- `tools`, `functions` and `response_format.json_schema` are counted as compact JSON text.

**Claude**
- Text is estimated per character class, with weights fitted on real `claude-opus-5-5` counts (see [Calibrating Claude](#calibrating-claude)):

  | Class | Default weight | Variable |
  |---|---|---|
  | CJK character (Chinese, Japanese kana, Hangul, full-width forms) | 1.1303 / char | `CLAUDE_CJK_TOKENS_PER_CHAR` |
  | Word (run of letters, any script) | 0.6221 / word | `CLAUDE_WORD_TOKENS_PER_WORD` |
  | Letter, on top of the word cost | 0.1959 / char | `CLAUDE_LETTER_TOKENS_PER_CHAR` |
  | Digit | 0.7731 / char | `CLAUDE_DIGIT_TOKENS_PER_CHAR` |
  | Punctuation and symbols (`{}[]":,` …) | 0.6742 / char | `CLAUDE_SYMBOL_TOKENS_PER_CHAR` |
  | Space, tab | 0.1409 / char | `CLAUDE_SPACE_TOKENS_PER_CHAR` |
  | Newline | 2.2288 / char | `CLAUDE_NEWLINE_TOKENS_PER_CHAR` |

  Each text value is rounded up separately. Every request adds 6 tokens of framing (`CLAUDE_TOKENS_PER_REQUEST`), and every message adds 2 more (`CLAUDE_TOKENS_PER_MESSAGE`), so a single-message request carries 8 tokens of overhead. Setting `CLAUDE_OTHER_CHARS_PER_TOKEN` switches back to the old two-coefficient formula (`cjk × CLAUDE_CJK_TOKENS_PER_CHAR + other chars / CLAUDE_OTHER_CHARS_PER_TOKEN`).
- Images cost `ceil(w × h / 750)`. If the long edge is over 1568 px, the image is first scaled down proportionally. The cost is capped at 1600 tokens.
- Video blocks (`video`, `video_url`) are not counted, because Claude does not accept video input. A warning is returned.
- Top-level `system` is counted, and so is `tools` (as JSON). When tools are present, the hidden tool system prompt adds 346 tokens, or 313 when `tool_choice` is `any` or `tool`.
- If `ANTHROPIC_API_KEY` is set, the service calls `POST /v1/messages/count_tokens` instead. If that call fails, it falls back to the local estimate.

**Gemini**
- Text uses the old two-coefficient formula: 1 token per CJK character plus 1 token per 4 other characters, both configurable. It has **not** been calibrated, because no real Gemini counts were available. Set `GEMINI_API_KEY` for exact numbers.
- Images: if both sides are 384 px or less, the cost is 258 tokens. Larger images are split into 768×768 tiles at 258 tokens each.
- Video costs about 263 tokens per second. The duration is read from `videoMetadata.startOffset` / `endOffset` first, then from the `video_duration` query param, then from a top-level `video_duration` field in the body (seconds, as a number or a string like `"60s"`). If neither is available, video is counted as 0 and a warning is returned. A custom `fps` adds 258 tokens for each extra frame per second.
- If `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set, the service calls `models/{model}:countTokens` instead. If that call fails, it falls back to the local estimate.

**Image dimensions** come from the file header. The parser supports PNG, JPEG, GIF, WebP and BMP. Base64 data is decoded directly. For URLs, the service streams only enough bytes to read the header, with a timeout and a size cap. If the size cannot be determined, the service uses a fallback and adds a warning: 1024×1024 for OpenAI, 1600 tokens for Claude, one tile for Gemini.

## Environment variables

All variables are optional.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Use Anthropic `count_tokens` for Claude |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | – | Use Gemini `countTokens` |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Proxy / gateway |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com` | Proxy / gateway |
| `DEFAULT_CLAUDE_MODEL` / `DEFAULT_GEMINI_MODEL` | `claude-sonnet-4-5` / `gemini-2.5-flash` | Used when the body has no `model` |
| `OFFICIAL_API_TIMEOUT` | `10` | Seconds |
| `CLAUDE_CJK_TOKENS_PER_CHAR` | `1.1303` | Claude text: tokens per CJK char |
| `CLAUDE_WORD_TOKENS_PER_WORD` / `CLAUDE_LETTER_TOKENS_PER_CHAR` | `0.6221` / `0.1959` | Claude text: letters |
| `CLAUDE_DIGIT_TOKENS_PER_CHAR` | `0.7731` | Claude text: digits |
| `CLAUDE_SYMBOL_TOKENS_PER_CHAR` | `0.6742` | Claude text: punctuation and symbols |
| `CLAUDE_SPACE_TOKENS_PER_CHAR` / `CLAUDE_NEWLINE_TOKENS_PER_CHAR` | `0.1409` / `2.2288` | Claude text: whitespace |
| `CLAUDE_OTHER_CHARS_PER_TOKEN` | – | If set, Claude uses the old formula: non-CJK chars per token |
| `GEMINI_CJK_TOKENS_PER_CHAR` | `1.0` | Gemini text coefficient |
| `GEMINI_OTHER_CHARS_PER_TOKEN` | `4.0` | Gemini text coefficient |
| `OPENAI_TOKENS_PER_MESSAGE` / `OPENAI_REPLY_PRIMING` | `3` / `3` | OpenAI framing |
| `CLAUDE_TOKENS_PER_REQUEST` | `6` | Claude framing, once per request |
| `CLAUDE_TOKENS_PER_MESSAGE` / `GEMINI_TOKENS_PER_MESSAGE` | `2` / `0` | Framing, per message |
| `CLAUDE_TOOL_SYSTEM_PROMPT_AUTO` / `_ANY` | `346` / `313` | Hidden tool prompt |
| `GEMINI_VIDEO_TOKENS_PER_SECOND` | `263` | Video rate |
| `GEMINI_AUDIO_TOKENS_PER_SECOND` | `32` | Audio-only parts |
| `IMAGE_FETCH_TIMEOUT` | `5` | Seconds |
| `IMAGE_FETCH_MAX_BYTES` | `10485760` | Download cap |
| `MAX_BODY_BYTES` | `20971520` | Request body cap (20 MB), enforced with `http.MaxBytesReader` |
| `ADDR` / `PORT` | `:8000` | Listen address |

## Known limitations

- **OpenAI text matches tiktoken exactly**, using the cookbook formula. Small differences from the API's billed `prompt_tokens` are possible, because OpenAI can change its framing tokens. Tool definitions are counted as JSON, but OpenAI renders them into a TypeScript-like format internally, so the tools count can be off by about 10–20%.
- **Claude text** is an approximation without the official API. On the 53-sample calibration set (`claude-opus-5-5`), the mean absolute error is about 6% overall: 4–6% for Chinese, English, JSON and code, and about 12% for mixed Chinese/English. Before calibration it was about 36%, and 50%+ for JSON and code. Rare scripts and emoji are not in the set and are less accurate. Other Claude models use the same tokenizer family, but they were not measured. Set `ANTHROPIC_API_KEY` to get exact numbers.
- **Gemini text** is not calibrated. It uses the old formula and is usually within about ±20–30%. Set `GEMINI_API_KEY` to get exact numbers.
- **Images** follow each provider's published formula. Image URLs that need authentication, or formats other than PNG, JPEG, GIF, WebP and BMP, fall back to a default size.
- **Video, audio and PDF**: Gemini video uses the published average rate of about 263 tokens per second. PDFs and audio without a known duration are not counted locally and produce a warning.
- Output tokens cannot be known in advance, so only the requested maximum is returned.
