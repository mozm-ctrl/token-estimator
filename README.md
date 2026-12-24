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

To check many cases at once, `scripts/compare-batch.py` sends built-in Chinese, English, JSON, code and image cases (plus an optional `--video clip.mp4`) to the estimator and to the gateway for each model in `--models` (default `claude-opus-5-5,gemini-3.6-flash,gpt-4o`). It prints the time of each gateway call next to the estimate and the real count, so every row can be matched to the gateway's request log: same time, 1 output token.

```bash
./scripts/compare-batch.py --video clip.mp4
```

## Chat page: see the estimate before sending

Open `http://localhost:8000/chat` in a browser. It is a small chat box. While you type, or after you attach an image or video, it shows how many input tokens the request would use if sent now, including the earlier turns of the conversation. Nothing reaches a model until you press **Send**. Sending forwards exactly the estimated request to `GATEWAY_URL` with `GATEWAY_KEY` (Claude models to `/v1/messages`, others to `/v1/chat/completions`), and shows the reply with the gateway's real input count next to the estimate.

```bash
export GATEWAY_URL=https://gw.opentoken.io GATEWAY_KEY=sk-...
./token-estimator      # then open http://localhost:8000/chat
```

Without the two variables the page still estimates, but cannot send. `/chat/send` only accepts requests from the same machine, because it spends the key held by the service.

## Interactive check

`scripts/ask.py [model]` is a small prompt: type text, or drag an image or video file into the terminal, and it prints the local estimate. With `GATEWAY_URL` / `GATEWAY_KEY` set, it also sends the same request to the gateway (`max_tokens` 1) and prints the real count next to it.

```bash
./scripts/ask.py claude-opus-5-5
> 今天是星期几？
  预估: 16   明细: 文本 8 / 图片 0 / 视频 0 / 开销 8
  网关实际: 15   差: +1 (+6.7%)
```

## OpenAI Responses API (Codex)

Bodies for `POST /v1/responses` (`instructions` plus `input` as a string or a list of items), as sent by Codex and the newer OpenAI SDKs, are recognised as OpenAI. Each input item is counted like the equivalent Chat Completions message: messages, `function_call` / `function_call_output`, and reasoning summaries; encrypted reasoning is not counted and produces a warning. gpt-5.x and later use 2 reply-priming tokens instead of 3. Measured through the OpenToken gateway, gpt-4o matches exactly (text and images). gpt-5.5 / gpt-5.6-sol match exactly on single-turn text, are about 1% off on a Codex-style request (long instructions, tools, tool calls), about 7% low on short multi-turn chats, and about 10% high on images.

Calibrated on real Codex desktop requests (gpt-5.6-sol), three things matter beyond plain text:
- **Images on gpt-5.5+ / gpt-6:** 1.2 tokens per 32×32 patch. `detail: "original"` and `"auto"` keep full resolution; `"high"` first fits the long edge into 2048 px.
- **Encrypted reasoning items** (`include: ["reasoning.encrypted_content"]`) are billed: about 1 token per 35 characters of `encrypted_content`.
- **Hosted tools** are billed by a hidden prompt, not their JSON: `web_search` 4436 tokens on gpt-5.x (310 on gpt-4o), `image_generation` 342. A `web_search_call` item in the input adds the same prompt.

On a 44,655-token Codex request (8 images, 29 reasoning items, web search and MCP tools) the estimate is 45,955 (+2.9%). It was −21% before these rules.

The proxy also handles `…/responses`, streaming included. To compare Codex, set `base_url = "http://localhost:8001"` for its provider in `~/.codex/config.toml` while the proxy runs.

## OpenAI image models (gpt-image-*)

Images API bodies (`/v1/images/generations` and `/v1/images/edits`: `model`, `prompt`, `size`, `quality`, `n`, plus `image` for edits as base64 / data URL, or a list) are recognised when the model starts with `gpt-image`, `chatgpt-image` or `dall-e`. Measured through the OpenToken gateway on gpt-image-2, gpt-image-2.5-sunburst and gpt-image-2.6-flare, which bill identically:

- **Input** (`input_tokens`): the prompt's text tokens, plus `ceil(1.62 × 32px patches)` per input image (1024×1024 → 1659, 512×512 → 415, 1536×1024 → 2489).
- **Output**, returned as `max_output_tokens`: `n` × the per-megapixel rate of `size`. Low is 272, medium 1056, high 4160, so 1024×1536 high = 6240. `quality: "auto"` bills like medium. `size: "auto"` costs 414 at low, and 1607 when both are auto or omitted.

All 15 measured cases match exactly. With `-proxy`, `…/images/generations` is compared live too. Usage is read from the end of the response, so multi-megabyte base64 images are not buffered.

## Comparing live traffic (proxy mode)

To see how the estimate compares with real billing on your own traffic, start the service with `-proxy <gateway URL>`. A second listener (default `:8001`) then forwards every request to that gateway unchanged, streaming included. Point your client's base URL at it instead of the gateway.

```bash
./token-estimator -proxy https://gw.opentoken.io      # estimator on :8000, proxy on :8001
export ANTHROPIC_BASE_URL=http://localhost:8001       # e.g. Claude Code / Anthropic SDKs
# OpenAI-compatible clients: base URL http://localhost:8001/v1
```

For every `POST …/v1/messages` and `…/chat/completions`, the proxy estimates the input locally before forwarding. It then reads the real input usage from the gateway's response, plain JSON or stream, and prints one line per call:

```
17:03:31 claude-opus-5-5        200  estimated     16  actual     15  +6.7%  out 18
17:03:34 gemini-3.6-flash       200  estimated      4  actual      5  -20.0%  out 5
```

For Claude, `actual` is `input_tokens + cache read + cache write`. For chat completions, it is `prompt_tokens`. Streaming chat completions only report usage when the request has `"stream_options":{"include_usage":true}`. Each call is also appended to `proxy-compare.jsonl` (`-proxy-log ""` turns that off). Other paths, such as `/v1/models`, are passed through without logging. API keys are forwarded but never logged. `PROXY_UPSTREAM` can be used instead of `-proxy`, and `-proxy-addr` changes the port.

## Calibrating the estimates

`estimator/testdata/calibration.json` holds 53 text samples in these categories: short and long Chinese, short and long English, mixed Chinese/English, pretty-printed and single-line JSON, code, and multi-turn conversations. For each model, every sample records its real input token count and where that count came from. Models measured: `claude-opus-5-5`, `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-3.1-flash-lite`, `gemini-3.1-pro-preview`, `gpt-4o` and `gpt-4.1`.

`go test ./estimator -run Calibration -v` prints the mean absolute percentage error (MAPE) per category, before and after calibration. The tests fail in these cases:
- Claude or Gemini: the overall MAPE of any calibrated model goes above 15%, a category goes above 20% (Claude) or 35% (Gemini), or the result is no better than the old formula.
- OpenAI: an estimate differs from the real `gpt-4o` / `gpt-4.1` usage at all.

`scripts/calibrate.py` (Python 3, standard library only) measures the real counts and refits the coefficients. The provider comes from the model name.

```bash
# Official APIs are preferred when their keys are set:
export ANTHROPIC_API_KEY=sk-ant-...       # Claude: /v1/messages/count_tokens
export GEMINI_API_KEY=...                 # Gemini: models/{m}:countTokens
# Otherwise, use a gateway's billed usage (max_tokens=1, 3 calls per sample, majority kept):
# Claude uses /v1/messages; Gemini and OpenAI use /v1/chat/completions.
export GATEWAY_URL=https://your-gateway.example.com GATEWAY_KEY=sk-...

./scripts/calibrate.py measure --refresh --model claude-opus-5-5 --model gemini-3.6-flash --model gpt-4o
./scripts/calibrate.py fit --model claude-opus-5-5     # prints suggested CLAUDE_* values
./scripts/calibrate.py fit --model gemini-3.6-flash --model gemini-3.8-flash --model gemini-3.1-flash-lite   # joint GEMINI_* fit
```

Keys are read only from the environment. They are never written to the sample file.

The current numbers come from the OpenToken gateway, because no official keys were available:
- Claude: `/v1/messages` usage. The gateway's `count_tokens` was not used, because it under-counts.
- Gemini: `/v1/chat/completions` usage. The native Gemini endpoints were not available on that plan.

After a model update, rerun the commands and copy the printed values into `estimator/settings.go` (`claudeClassDefaults` / `geminiClassDefaults`).

**Gemini models.** Single characters show that, through the OpenAI-compatible layer, Gemini has no message framing: `a` costs 1 token on 3.6/3.8-flash and 2 on 3.1-flash-lite. So `GEMINI_TOKENS_PER_MESSAGE` stays 0. Per model:
- `gemini-3.6-flash` and `gemini-3.8-flash` returned identical counts on all 53 samples.
- `gemini-3.1-flash-lite` differs by at most a couple of tokens.

One shared set of `GEMINI_*` weights therefore covers all three, and per-model weights are not needed. `gemini-3.1-pro-preview` was measured but is left out of the fit, because its gateway counts look inconsistent: 32 of 53 match `gpt-4o` exactly, and the rest match the flash models.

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
- Text is estimated per character class, with weights fitted on real `claude-opus-5-5` counts (see [Calibrating the estimates](#calibrating-the-estimates)):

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
- Images on Claude 5 models (`claude-opus-5*`, `claude-sonnet-5*`, `claude-haiku-5*`, `claude-fable-*` and any other name that is not Claude 3.x/4.x) cost one token per 28×28 patch plus 3 per image. The image is first scaled so its long edge is at most 2576 px, then shrunk further until the patch grid fits in 4784 patches (about 3.75 MP), so the maximum is 4787 tokens. This matched real gateway usage exactly on 14 sizes from 28×28 to 8000×1000, and is the same on opus-5-5, opus-5-6, sonnet-5-6, haiku-5-5 and fable-5-2.
- Images on Claude 3.x/4.x cost `ceil(w × h / 750)`. If the long edge is over 1568 px, the image is first scaled down proportionally. The cost is capped at 1600 tokens. `CLAUDE_IMAGE_PROFILE=patch|legacy` forces one rule for every model.
- Video blocks (`video`, `video_url`) are not counted, because Claude does not accept video input. A warning is returned.
- Top-level `system` is counted, and so is `tools` (as JSON). When tools are present, the hidden tool system prompt adds 346 tokens, or 313 when `tool_choice` is `any` or `tool`.
- If `ANTHROPIC_API_KEY` is set, the service calls `POST /v1/messages/count_tokens` instead. If that call fails, it falls back to the local estimate.

**Gemini**
- Text uses the same character classes as Claude, but with its own `GEMINI_*` weights. They were fitted jointly on `gemini-3.6-flash`, `gemini-3.8-flash` and `gemini-3.1-flash-lite`:

  | Class | Default weight | Variable |
  |---|---|---|
  | CJK character | 0.5541 / char | `GEMINI_CJK_TOKENS_PER_CHAR` |
  | Word / letter | 0.6382 / word + 0.033 / char | `GEMINI_WORD_TOKENS_PER_WORD` / `GEMINI_LETTER_TOKENS_PER_CHAR` |
  | Digit | 1.2154 / char | `GEMINI_DIGIT_TOKENS_PER_CHAR` |
  | Punctuation and symbols | 0.4752 / char | `GEMINI_SYMBOL_TOKENS_PER_CHAR` |
  | Space, tab / newline | 0.2915 / 2.1259 per char | `GEMINI_SPACE_TOKENS_PER_CHAR` / `GEMINI_NEWLINE_TOKENS_PER_CHAR` |

  Gemini is much cheaper per Chinese character than Claude: about 0.55 tokens, against 1.13. There is no per-message overhead. Setting `GEMINI_OTHER_CHARS_PER_TOKEN` switches back to the old formula (1 token per CJK char + 1 per 4 other chars).
- **Images, video and audio follow one of three billing profiles, chosen from the model name.** The profiles were measured with a real 11.3 s 1280×720 H.264/AAC clip, 2–11 s trims of it, re-encodes at 82 KB–2.6 MB and 224p–720p, a video-only copy, AAC-only audio, and PNGs. Every one of the 50 measurements is within 2.1%, and the average error is 0.3% (`TestGeminiMediaMatchesMeasurements`).

  | Profile | Models | Image | Video | Audio |
  |---|---|---|---|---|
  | `bytes` | `gemini-3.6*`, `gemini-3.8*`, `gemini-4*`, `gemini-helium*` | 1120 flat | `ceil(file bytes / 360)`, at least 258 | `ceil(file bytes / 421)` |
  | `duration` | `gemini-3-*`, `gemini-3.0*`, `gemini-3.1*`, `gemini-3.5*` | 1065 flat | 64.2 / s of video track + 24.3 / s of its audio track | 25.2 / s |
  | `legacy` | everything else (Gemini 2.x) | 258 per 768×768 tile (≤384×384 = 258) | 263 / s | 32 / s |

  In the `bytes` profile, a video costs the same whatever its length or resolution: only the encoded file size matters. Re-encoding the 11.3 s clip from 2.6 MB to 226 KB cut its cost from 7306 to 630 tokens.
- **Where the video duration comes from**, first match wins:
  1. `videoMetadata.startOffset` / `endOffset`.
  2. The MP4/MOV/M4A header of inline data, read from the box headers only. Nothing is decoded.
  3. The `video_duration` query parameter.
  4. A top-level `video_duration` field (seconds, as a number or a string like `"60s"`).

  If none of these is available, video counts as 0 and a warning is returned.
- In the `bytes` profile, a video given only as a URI (no inline data) or clipped with `videoMetadata` falls back to the per-second rate, with a warning. A custom `fps` adds 258 tokens for each extra frame per second.
- Gemini models called with an OpenAI-style body (`messages`, as through a gateway's `/v1/chat/completions`) are counted too. Media in `image_url` / `file` / `video_url` data URLs and in `input_audio` parts are routed through the rules above.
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
| `GEMINI_CJK_TOKENS_PER_CHAR` | `0.5541` | Gemini text: tokens per CJK char |
| `GEMINI_WORD_TOKENS_PER_WORD` / `GEMINI_LETTER_TOKENS_PER_CHAR` | `0.6382` / `0.033` | Gemini text: letters |
| `GEMINI_DIGIT_TOKENS_PER_CHAR` / `GEMINI_SYMBOL_TOKENS_PER_CHAR` | `1.2154` / `0.4752` | Gemini text: digits, symbols |
| `GEMINI_SPACE_TOKENS_PER_CHAR` / `GEMINI_NEWLINE_TOKENS_PER_CHAR` | `0.2915` / `2.1259` | Gemini text: whitespace |
| `GEMINI_OTHER_CHARS_PER_TOKEN` | – | If set, Gemini uses the old formula: non-CJK chars per token |
| `OPENAI_TOKENS_PER_MESSAGE` / `OPENAI_REPLY_PRIMING` | `3` / `3` | OpenAI framing |
| `CLAUDE_TOKENS_PER_REQUEST` | `6` | Claude framing, once per request |
| `CLAUDE_TOKENS_PER_MESSAGE` / `GEMINI_TOKENS_PER_MESSAGE` | `2` / `0` | Framing, per message |
| `CLAUDE_TOOL_SYSTEM_PROMPT_AUTO` / `_ANY` | `346` / `313` | Hidden tool prompt |
| `GEMINI_VIDEO_TOKENS_PER_SECOND` | `263` | Video rate |
| `GEMINI_AUDIO_TOKENS_PER_SECOND` | `32` | Audio-only parts |
| `GEMINI_MEDIA_PROFILE` | – | Force `bytes`, `duration` or `legacy` for every model |
| `GEMINI_BYTES_IMAGE_TOKENS` / `GEMINI_VIDEO_BYTES_PER_TOKEN` / `GEMINI_AUDIO_BYTES_PER_TOKEN` | `1120` / `360` / `421` | `bytes` profile |
| `GEMINI_DURATION_IMAGE_TOKENS` | `1065` | `duration` profile: per image |
| `GEMINI_DURATION_VIDEO_TOKENS_PER_SECOND` / `GEMINI_DURATION_VIDEO_AUDIO_TOKENS_PER_SECOND` | `64.2` / `24.3` | `duration` profile: video track / its audio track |
| `GEMINI_DURATION_AUDIO_TOKENS_PER_SECOND` | `25.2` | `duration` profile: audio-only parts |
| `IMAGE_FETCH_TIMEOUT` | `5` | Seconds |
| `IMAGE_FETCH_MAX_BYTES` | `10485760` | Download cap |
| `MAX_BODY_BYTES` | `20971520` | Request body cap (20 MB), enforced with `http.MaxBytesReader` |
| `ADDR` / `PORT` | `:8000` | Listen address |

## Known limitations

- **OpenAI text matches tiktoken exactly**, using the cookbook formula. Small differences from the API's billed `prompt_tokens` are possible, because OpenAI can change its framing tokens. Tool definitions are counted as JSON, but OpenAI renders them into a TypeScript-like format internally, so the tools count can be off by about 10–20%.
- **Claude text** is an approximation without the official API. On the 53-sample calibration set (`claude-opus-5-5`), the mean absolute error is about 6% overall: 4–6% for Chinese, English, JSON and code, and about 12% for mixed Chinese/English. Before calibration it was about 36%, and 50%+ for JSON and code. Rare scripts and emoji are not in the set and are less accurate. Other Claude models use the same tokenizer family, but they were not measured. Set `ANTHROPIC_API_KEY` to get exact numbers.
- **Gemini text** (calibration set, `gemini-3.6-flash` / `3.8-flash` / `3.1-flash-lite`): the overall MAPE is about 8–10%, against about 40% before calibration. English, JSON and code come out at 0–5%. Short Chinese strings, which are only 1–13 tokens, have the largest relative error, about 27–32%, but that is usually only 1–3 tokens. Multi-turn requests are about 23% on 3.6/3.8-flash, because the chat-completions layer adds a few tokens per turn. Pro models were not calibrated. Set `GEMINI_API_KEY` to get exact numbers.
- **OpenAI** is exact: it matched real `gpt-4o` and `gpt-4.1` gateway usage on all 53 samples.
- **Images** follow each provider's published formula. Image URLs that need authentication, or formats other than PNG, JPEG, GIF, WebP and BMP, fall back to a default size.
- **Gemini video, audio and images** match the measured gateway billing within about 2%. These rules were measured through one gateway, OpenToken `/v1/chat/completions`, on 2026-12-23. The `bytes` rule in particular looks like that gateway's own pricing, so another gateway or Google's API may bill differently. Rerun the measurements, or set `GEMINI_API_KEY`, if your billing source differs. Only H.264/AAC MP4 was tested; other codecs and containers (WebM, MKV) cannot be read for duration. PDFs, and audio without a known duration, are not counted locally and produce a warning.
- Output tokens cannot be known in advance, so only the requested maximum is returned.
