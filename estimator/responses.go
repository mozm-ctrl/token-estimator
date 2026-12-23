package estimator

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
func responsesToMessages(body *Object, c *Context) []any {
	var msgs []any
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
				if _, ok := asString(out); !ok {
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
				if truthy(item.Get("encrypted_content")) {
					encrypted = true
				}
			default:
				msgs = append(msgs, chatMessage("user", toJSONText(item)))
			}
		}
		if encrypted {
			c.Warn("Encrypted reasoning items were not counted; the real input may be higher.")
		}
	}
	return msgs
}
