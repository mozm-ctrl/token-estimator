package estimator

import (
	"math"
	"strings"
)

// OpenAI Responses API bodies (POST /v1/responses), as sent by Codex and the
// newer OpenAI SDKs: `instructions` plus `input` (a string or a list of
// items) instead of `messages`. Measured through the OpenToken gateway, the
// Responses API bills the same as Chat Completions for the equivalent
// messages (e.g. input "a" = 8 on gpt-4o both ways, instructions = one
// developer message), so the body is rewritten into Chat Completions messages
// and counted by the OpenAI estimator.

// isResponsesBody reports whether body uses the Responses API shape.
func isResponsesBody(body *Object) bool {
	if _, ok := asList(body.Get("messages")); ok {
		return false
	}
	switch body.Get("input").(type) {
	case string, []any:
		return true
	}
	_, ok := asString(body.Get("instructions"))
	return ok && body.Has("model")
}

func chatMessage(role string, content any) *Object {
	m := NewObject()
	m.Set("role", role)
	m.Set("content", content)
	return m
}

// responsesToMessages converts instructions + input items into Chat
// Completions messages. Items without a direct equivalent keep their text.
//
// It also returns tokens with no message equivalent: encrypted reasoning items,
// billed at about one token per 35.4 characters of encrypted_content (29 items,
// 174,680 chars -> ~4,930 tokens, measured on gpt-5.6-sol).
func responsesToMessages(body *Object, c *Context) ([]any, int) {
	var msgs []any
	extra := 0.0
	if s, ok := asString(body.Get("instructions")); ok && s != "" {
		msgs = append(msgs, chatMessage("developer", s))
	}
	switch in := body.Get("input").(type) {
	case string:
		msgs = append(msgs, chatMessage("user", in))
	case []any:
		encrypted := false
		for _, it := range in {
			if s, ok := asString(it); ok {
				msgs = append(msgs, chatMessage("user", s))
				continue
			}
			item, ok := asObject(it)
			if !ok {
				continue
			}
			typ := str(item.Get("type"))
			switch {
			case item.Has("role") && (typ == "" || typ == "message"):
				msgs = append(msgs, chatMessage(str(item.Get("role")), item.Get("content")))
			case typ == "function_call" || typ == "custom_tool_call":
				call := NewObject()
				fn := NewObject()
				fn.Set("name", item.Get("name"))
				fn.Set("arguments", pyOr(item.Get("arguments"), item.Get("input"), ""))
				call.Set("function", fn)
				m := chatMessage("assistant", "")
				m.Set("tool_calls", []any{call})
				msgs = append(msgs, m)
			case typ == "function_call_output" || typ == "custom_tool_call_output":
				out := item.Get("output")
				if parts, ok := asList(out); ok { // [{type: input_text, text}, ...]
					out = parts
				} else if _, ok := asString(out); !ok {
					out = toJSONText(out)
				}
				msgs = append(msgs, chatMessage("tool", out))
			case typ == "reasoning":
				// Only the readable summary can be counted; encrypted reasoning
				// is opaque and its billed size is unknown.
				if parts, ok := asList(item.Get("summary")); ok {
					for _, p := range parts {
						if po, ok := asObject(p); ok {
							msgs = append(msgs, chatMessage("assistant", str(po.Get("text"))))
						}
					}
				}
				if enc, ok := asString(item.Get("encrypted_content")); ok && enc != "" {
					encrypted = true
					extra += float64(len(enc)) / reasoningCharsPerToken
				}
			default:
				msgs = append(msgs, chatMessage("user", toJSONText(item)))
			}
		}
		if encrypted {
			c.Warn("Encrypted reasoning items are estimated from their size (about 1 token per 35 characters).")
		}
	}
	return msgs, int(math.Ceil(extra))
}

const reasoningCharsPerToken = 35.4

// responsesImplicitToolTokens: a web_search_call item in the input brings in
// the hidden web search prompt even when the tools list has no web_search.
func responsesImplicitToolTokens(body *Object, model string) int {
	if tools, ok := asList(body.Get("tools")); ok {
		for _, t := range tools {
			if o, ok := asObject(t); ok {
				if _, b := builtinToolTokens(str(o.Get("type")), model); b && strings.HasPrefix(str(o.Get("type")), "web_search") {
					return 0
				}
			}
		}
	}
	if in, ok := asList(body.Get("input")); ok {
		for _, it := range in {
			if o, ok := asObject(it); ok && str(o.Get("type")) == "web_search_call" {
				v, _ := builtinToolTokens("web_search", model)
				return v
			}
		}
	}
	return 0
}
