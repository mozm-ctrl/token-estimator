package estimator

import "strings"

// Providers lists the supported provider names.
var Providers = []string{"openai", "claude", "gemini"}

var providerAliases = map[string]string{
	"openai":    "openai",
	"gpt":       "openai",
	"claude":    "claude",
	"anthropic": "claude",
	"gemini":    "gemini",
	"google":    "gemini",
}

// NormalizeProvider maps a user-supplied name (or alias) to a provider, or "".
func NormalizeProvider(name string) string {
	return providerAliases[strings.ToLower(strings.TrimSpace(name))]
}

func eachBlock(messages any, fn func(block *Object) bool) {
	list, ok := asList(messages)
	if !ok {
		return
	}
	for _, m := range list {
		msg, ok := asObject(m)
		if !ok {
			continue
		}
		content, ok := asList(msg.Get("content"))
		if !ok {
			continue
		}
		for _, b := range content {
			if block, ok := asObject(b); ok {
				if fn(block) {
					return
				}
			}
		}
	}
}

// HasKnownFormat reports whether body carries input in a shape one of the
// providers uses: a `messages` array (OpenAI / Claude), a top-level `system`
// (Claude), or `contents` / `systemInstruction` (Gemini).
func HasKnownFormat(body *Object) bool {
	if _, ok := asList(body.Get("messages")); ok {
		return true
	}
	if isResponsesBody(body) { // OpenAI Responses API
		return true
	}
	if isGPTImageBody(body) { // OpenAI Images API (gpt-image-*)
		return true
	}
	switch body.Get("contents").(type) {
	case []any, *Object:
		return true
	}
	return body.Has("system") || body.Has("systemInstruction") || body.Has("system_instruction")
}

// DetectProvider applies the format rules (first match wins):
//
//  1. contents[].parts present                                 -> gemini
//  2. messages + (top-level system or Claude-only blocks)      -> claude
//  3. messages with image_url / role: system / anything else   -> openai
//
// A plain-text body matching neither 1 nor 2 falls back to the model name.
func DetectProvider(body *Object) string {
	switch contents := body.Get("contents").(type) {
	case []any:
		for _, c := range contents {
			if o, ok := asObject(c); ok && o.Has("parts") {
				return "gemini"
			}
		}
	case *Object:
		if contents.Has("parts") {
			return "gemini"
		}
	}
	if body.Has("systemInstruction") || body.Has("system_instruction") || body.Has("generationConfig") {
		return "gemini"
	}

	if body.Has("system") {
		return "claude"
	}
	claude := false
	eachBlock(body.Get("messages"), func(block *Object) bool {
		switch str(block.Get("type")) {
		case "image", "document":
			if _, ok := asObject(block.Get("source")); ok {
				claude = true
			}
		case "tool_use", "tool_result", "thinking", "redacted_thinking":
			claude = true
		}
		return claude
	})
	if claude {
		return "claude"
	}
	// Claude-style tool definitions use `input_schema`.
	if tools, ok := asList(body.Get("tools")); ok {
		for _, t := range tools {
			if o, ok := asObject(t); ok && o.Has("input_schema") {
				return "claude"
			}
		}
	}
	// Tiebreaker for plain-text bodies that match neither rule: trust the model name.
	model := ""
	if m := pyOr(body.Get("model"), ""); m != nil {
		model = strings.ToLower(pyStr(m))
	}
	if hasAnyPrefix(model, "claude", "anthropic") {
		return "claude"
	}
	if hasAnyPrefix(model, "gemini", "models/gemini") {
		return "gemini"
	}
	return "openai"
}
