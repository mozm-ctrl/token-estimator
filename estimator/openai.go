package estimator

import "math"

// OpenAI bills roughly 10 tokens per second of gpt-4o audio input.
const openAIAudioTokensPerSecond = 10

func openAIMaxOutputTokens(body *Object) *int64 {
	for _, key := range []string{"max_completion_tokens", "max_tokens", "max_output_tokens"} {
		if v, ok := asInt(body.Get(key)); ok {
			return &v
		}
	}
	return nil
}

type openAIEstimator struct {
	c     *Context
	model string
	bd    *Breakdown
}

func (e *openAIEstimator) count(text string) int { return CountOpenAIText(text, e.model) }

func (e *openAIEstimator) imagePartTokens(part *Object) int {
	var url, detail string
	switch iu := part.Get("image_url").(type) {
	case string:
		url, detail = iu, str(pyOr(part.Get("detail"), "auto")) // Responses input_image
	case *Object:
		url = str(iu.Get("url"))
		detail = str(pyOr(iu.Get("detail"), "auto"))
	default:
		return 0
	}
	var size *Size
	if _, data, ok := ParseDataURL(url); ok {
		size = sizePtr(SizeFromBase64(data))
		if size == nil {
			e.c.Warn("Could not parse base64 image header; assumed 1024x1024.")
		}
	} else if detail != "low" {
		size = sizePtr(e.c.FetchImageSize(url))
		if size == nil {
			e.c.Warn("Image size unknown; assumed 1024x1024.")
		}
	}
	return OpenAIImageTokens(size, detail, e.model)
}

func (e *openAIEstimator) content(content any) {
	switch x := content.(type) {
	case nil:
		return
	case string:
		e.bd.Text += e.count(x)
		return
	case []any:
		for _, p := range x {
			if s, ok := asString(p); ok {
				e.bd.Text += e.count(s)
				continue
			}
			part, ok := asObject(p)
			if !ok {
				continue
			}
			e.part(part)
		}
	default:
		e.bd.Text += e.count(toJSONText(content))
	}
}

func (e *openAIEstimator) part(part *Object) {
	if isVideoPart(part) {
		warnUnsupportedVideo(e.c, "OpenAI")
		return
	}
	switch ptype := str(part.Get("type")); ptype {
	case "text", "input_text", "output_text", "refusal":
		e.bd.Text += e.count(str(pyOr(part.Get("text"), part.Get("refusal"), "")))
	case "image_url", "input_image":
		if ptype == "input_image" && !part.Has("image_url") {
			inner := NewObject()
			inner.Set("url", firstPresent(part, "url", ""))
			inner.Set("detail", firstPresent(part, "detail", "auto"))
			wrapped := NewObject()
			wrapped.Set("image_url", inner)
			part = wrapped
		}
		e.bd.Image += e.imagePartTokens(part)
	case "input_audio":
		audio, _ := asObject(pyOr(part.Get("input_audio"), NewObject()))
		dur := pyOr(audio.Get("duration"), audio.Get("duration_seconds"))
		if f, ok := asFloat(dur); ok {
			e.bd.Audio += int(math.RoundToEven(f * openAIAudioTokensPerSecond))
		} else {
			e.c.Warn("OpenAI input_audio without duration is not counted.")
		}
	case "file":
		e.c.Warn("OpenAI file inputs (PDF etc.) are not counted locally.")
	default:
		e.bd.Text += e.count(toJSONText(part))
	}
}

// firstPresent mirrors Python's d.get(key, default).
func firstPresent(o *Object, key string, def any) any {
	if o.Has(key) {
		return o.Get(key)
	}
	return def
}

func estimateOpenAI(body *Object, c *Context) localEstimate {
	if isGPTImageBody(body) {
		return estimateGPTImage(body, c)
	}
	modelVal := body.Get("model")
	model, _ := asString(modelVal)
	s := c.Settings
	bd := &Breakdown{}
	e := &openAIEstimator{c: c, model: model, bd: bd}

	messages, _ := asList(pyOr(body.Get("messages"), []any{}))
	if isResponsesBody(body) {
		var extra int
		messages, extra = responsesToMessages(body, c)
		bd.Overhead += extra
		bd.Tools += responsesImplicitToolTokens(body, model)
	}
	for _, m := range messages {
		msg, ok := asObject(m)
		if !ok {
			continue
		}
		bd.Overhead += s.OpenAITokensPerMessage
		for _, key := range msg.Keys() {
			value := msg.Get(key)
			switch {
			case key == "content":
				e.content(value)
			case key == "tool_calls":
				if calls, ok := asList(value); ok {
					for _, call := range calls {
						callObj, _ := asObject(pyOr(call, NewObject()))
						fn, _ := asObject(pyOr(callObj.Get("function"), NewObject()))
						bd.Text += e.count(str(firstPresent(fn, "name", "")))
						bd.Text += e.count(str(pyOr(firstPresent(fn, "arguments", ""), "")))
					}
				}
			case key == "function_call":
				if fc, ok := asObject(value); ok {
					bd.Text += e.count(str(firstPresent(fc, "name", "")))
					bd.Text += e.count(str(pyOr(firstPresent(fc, "arguments", ""), "")))
				}
			default:
				// role, name, tool_call_id ... are tokenized as in the OpenAI cookbook.
				if sv, ok := asString(value); ok {
					bd.Overhead += e.count(sv)
					if key == "name" {
						bd.Overhead++
					}
				}
			}
		}
	}
	if len(messages) > 0 {
		bd.Overhead += openAIReplyPriming(model, s)
	}

	if tools, ok := asList(body.Get("tools")); ok && len(tools) > 0 && !isResponsesBody(body) &&
		hasAnyPrefix(toLower(model), "gpt-5", "gpt-6") {
		// gpt-5+ Chat Completions add a fixed tool preamble on top of the
		// definitions (1 tool: 122 vs 41 on gpt-4o, 2 tools: 163 vs 82).
		bd.Tools += gpt5ChatToolPreamble
	}
	if tools, ok := asList(body.Get("tools")); ok && e.hasSpecialTools(tools) {
		bd.Tools += e.toolsTokens(tools)
	} else if defs := body.Get("tools"); truthy(defs) {
		bd.Tools += e.count(toJSONText(defs))
	}
	if defs := body.Get("functions"); truthy(defs) {
		bd.Tools += e.count(toJSONText(defs))
	}
	if rf, ok := asObject(body.Get("response_format")); ok && str(rf.Get("type")) == "json_schema" {
		bd.Tools += e.count(toJSONText(rf.Get("json_schema")))
	}

	return localEstimate{model: modelVal, breakdown: *bd, maxOutput: openAIMaxOutputTokens(body)}
}

// openAIReplyPriming is 3 tokens for gpt-4o / gpt-4.1 and older, but 2 for
// gpt-5.x and later (measured: input "a" = 8 on gpt-4o, 7 on gpt-5.6-sol, via
// both Chat Completions and Responses). OPENAI_REPLY_PRIMING overrides both.
func openAIReplyPriming(model string, s Settings) int {
	if envStr("OPENAI_REPLY_PRIMING") == "" && hasAnyPrefix(toLower(model), "gpt-5", "gpt-6") {
		return 2
	}
	return s.OpenAIReplyPriming
}

// Built-in (hosted) tools are not billed by their JSON: the provider injects
// its own instructions instead. Measured via the OpenToken gateway's
// /v1/responses usage on 2026-12-23 (usage with the tool minus without).
func builtinToolTokens(typ, model string) (int, bool) {
	gpt5 := hasAnyPrefix(toLower(model), "gpt-5", "gpt-6")
	switch typ {
	case "web_search", "web_search_preview", "web_search_2025_08_26", "web_search_preview_2025_03_11":
		if gpt5 {
			return 4436, true
		}
		return 310, true
	case "image_generation":
		return 342, true
	case "local_shell":
		return 0, true
	}
	return 0, false
}

// customToolExtra: freeform ("custom") tools cost about 27 tokens more than
// their JSON (45 vs 18 for a minimal one on gpt-5.6-sol).
const customToolExtra = 27

// hasSpecialTools reports whether any tool is hosted or freeform; plain
// function tools keep the original whole-array JSON count.
func (e *openAIEstimator) hasSpecialTools(tools []any) bool {
	for _, t := range tools {
		if o, ok := asObject(t); ok {
			typ := str(o.Get("type"))
			if _, b := builtinToolTokens(typ, e.model); b || typ == "custom" {
				return true
			}
		}
	}
	return false
}

func (e *openAIEstimator) toolsTokens(tools []any) int {
	n := 0
	for _, t := range tools {
		o, ok := asObject(t)
		if !ok {
			n += e.count(toJSONText(t))
			continue
		}
		typ := str(o.Get("type"))
		if v, ok := builtinToolTokens(typ, e.model); ok {
			n += v
			continue
		}
		n += e.count(toJSONText(o))
		if typ == "custom" {
			n += customToolExtra
		}
	}
	return n
}

const gpt5ChatToolPreamble = 76
