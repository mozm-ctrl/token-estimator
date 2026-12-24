package estimator

func claudeMaxOutputTokens(body *Object) *int64 {
	if v, ok := asInt(body.Get("max_tokens")); ok {
		return &v
	}
	return nil
}

type claudeEstimator struct {
	c     *Context
	bd    *Breakdown
	patch bool // Claude 5+ high-resolution image billing
}

func (e *claudeEstimator) text(s string) int { return ApproxTextTokens(s, e.c.Settings.ClaudeText) }

func (e *claudeEstimator) imageBlockTokens(block *Object) int {
	source, _ := asObject(pyOr(block.Get("source"), NewObject()))
	var size *Size
	switch stype := source.Get("type"); stype {
	case "base64":
		size = sizePtr(SizeFromBase64(str(firstPresent(source, "data", ""))))
		if size == nil {
			e.c.Warn("Could not parse base64 image header; assumed the maximum image cost.")
		}
	case "url":
		size = sizePtr(e.c.FetchImageSize(str(firstPresent(source, "url", ""))))
		if size == nil {
			e.c.Warn("Image size unknown; assumed the maximum image cost.")
		}
	default:
		e.c.Warn("Claude image source type '" + pyStr(stype) + "' not resolvable; assumed the maximum image cost.")
	}
	if e.patch {
		return ClaudePatchImageTokens(size)
	}
	return ClaudeImageTokens(size)
}

func (e *claudeEstimator) content(content any) {
	switch x := content.(type) {
	case nil:
		return
	case string:
		e.bd.Text += e.text(x)
		return
	case []any:
		for _, b := range x {
			if s, ok := asString(b); ok {
				e.bd.Text += e.text(s)
				continue
			}
			if block, ok := asObject(b); ok {
				e.block(block)
			}
		}
	default:
		e.bd.Text += e.text(toJSONText(content))
	}
}

func (e *claudeEstimator) block(block *Object) {
	if isVideoPart(block) {
		warnUnsupportedVideo(e.c, "Claude")
		return
	}
	switch str(block.Get("type")) {
	case "text":
		e.bd.Text += e.text(str(firstPresent(block, "text", "")))
	case "image":
		e.bd.Image += e.imageBlockTokens(block)
	case "tool_use":
		e.bd.Text += e.text(str(firstPresent(block, "name", "")))
		e.bd.Text += e.text(toJSONText(firstPresent(block, "input", NewObject())))
	case "tool_result":
		e.content(block.Get("content"))
	case "thinking":
		e.bd.Text += e.text(str(firstPresent(block, "thinking", "")))
	case "document":
		src, _ := asObject(pyOr(block.Get("source"), NewObject()))
		switch str(src.Get("type")) {
		case "text":
			e.bd.Text += e.text(str(firstPresent(src, "data", "")))
		case "content":
			e.content(src.Get("content"))
		default:
			e.c.Warn("Claude PDF/document blocks are not counted locally (configure ANTHROPIC_API_KEY).")
		}
	default:
		e.bd.Text += e.text(toJSONText(block))
	}
}

func estimateClaude(body *Object, c *Context) localEstimate {
	s := c.Settings
	bd := &Breakdown{}
	e := &claudeEstimator{c: c, bd: bd, patch: claudeUsesPatchImages(str(pyOr(body.Get("model"), "")), s)}

	bd.Overhead += s.ClaudeTokensPerRequest
	e.content(body.Get("system"))

	messages, _ := asList(pyOr(body.Get("messages"), []any{}))
	for _, m := range messages {
		msg, ok := asObject(m)
		if !ok {
			continue
		}
		bd.Overhead += s.ClaudeTokensPerMessage
		e.content(msg.Get("content"))
	}

	if tools := body.Get("tools"); truthy(tools) {
		bd.Tools += e.text(toJSONText(tools))
		choice := "auto"
		if tc, ok := asObject(body.Get("tool_choice")); ok {
			choice = str(firstPresent(tc, "type", "auto"))
		}
		switch {
		case e.patch && envStr("CLAUDE_TOOL_SYSTEM_PROMPT_AUTO") == "" && envStr("CLAUDE_TOOL_SYSTEM_PROMPT_ANY") == "":
			// Claude 5: one hidden tool prompt regardless of tool_choice.
			bd.Overhead += claude5ToolSystemPrompt
		case choice == "any" || choice == "tool":
			bd.Overhead += s.ClaudeToolSystemPromptAny
		default:
			bd.Overhead += s.ClaudeToolSystemPromptAuto
		}
	}

	return localEstimate{model: body.Get("model"), breakdown: *bd, maxOutput: claudeMaxOutputTokens(body)}
}

// claude5ToolSystemPrompt: hidden tool-use prompt on Claude 5 models, the same
// for tool_choice auto/any/tool/none. Measured on claude-opus-5-5 via the
// gateway: 1 tool = 361, 2 tools = 470, no tools = 9; the tool JSON accounts
// for 64 and 179 tokens, leaving ~290.
const claude5ToolSystemPrompt = 290
