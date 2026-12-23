package estimator

import (
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Tokens for one sampled video frame. The default 1 fps gives ~263 tokens per
// second of video (frame + audio track); a custom fps adds/removes frames.
const geminiFrameTokens = 258

var durationRe = regexp.MustCompile(`^\s*(-?\d+(?:\.\d+)?)\s*s?\s*$`)

func geminiMaxOutputTokens(body *Object) *int64 {
	gc, ok := asObject(pyOr(body.Get("generationConfig"), body.Get("generation_config"), NewObject()))
	if !ok {
		return nil
	}
	if v, ok := asInt(getOr(gc, "maxOutputTokens", "max_output_tokens")); ok {
		return &v
	}
	return nil
}

// ParseDuration parses protobuf Duration strings like "12.5s" or plain numbers.
func ParseDuration(v any) (float64, bool) {
	if f, ok := asFloat(v); ok {
		return f, true
	}
	if s, ok := asString(v); ok {
		if m := durationRe.FindStringSubmatch(s); m != nil {
			f, err := strconv.ParseFloat(m[1], 64)
			return f, err == nil
		}
	}
	return 0, false
}

// loadBodyVideoDuration reads the optional top-level `video_duration` field
// (seconds, as a number or a "60s" string). The ?video_duration= query
// parameter, when given, takes precedence over it.
func (c *Context) loadBodyVideoDuration(body *Object) error {
	if c.VideoDuration != nil || !body.Has("video_duration") {
		return nil
	}
	raw := body.Get("video_duration")
	if raw == nil {
		return nil
	}
	d, ok := ParseDuration(raw)
	if !ok || d < 0 || math.IsNaN(d) || math.IsInf(d, 0) {
		return &ErrInvalidField{Field: "video_duration", Reason: "must be a number of seconds >= 0"}
	}
	c.VideoDuration = &d
	return nil
}

func videoMetadata(part *Object) *Object {
	vm, ok := asObject(pyOr(part.Get("videoMetadata"), part.Get("video_metadata"), NewObject()))
	if !ok {
		return NewObject()
	}
	return vm
}

func videoDurationFromPart(part *Object) (float64, bool) {
	vm := videoMetadata(part)
	start, hasStart := ParseDuration(getOr(vm, "startOffset", "start_offset"))
	if end, ok := ParseDuration(getOr(vm, "endOffset", "end_offset")); ok {
		if !hasStart {
			start = 0
		}
		return math.Max(end-start, 0), true
	}
	for _, key := range []string{"duration", "durationSeconds", "duration_seconds"} {
		if d, ok := ParseDuration(vm.Get(key)); ok {
			return d, true
		}
	}
	return 0, false
}

func videoFPS(part *Object) (float64, bool) {
	if f, ok := asFloat(videoMetadata(part).Get("fps")); ok && f > 0 {
		return f, true
	}
	return 0, false
}

func mimeOf(o *Object) string {
	return strings.ToLower(str(pyOr(o.Get("mimeType"), o.Get("mime_type"), "")))
}

type geminiEstimator struct {
	c          *Context
	bd         *Breakdown
	videoParts int
}

func (e *geminiEstimator) text(s string) int { return ApproxTextTokens(s, e.c.Settings.GeminiText) }

func (e *geminiEstimator) part(p any) {
	part, ok := asObject(p)
	if !ok {
		return
	}
	s := e.c.Settings
	if part.Has("text") {
		e.bd.Text += e.text(str(pyOr(part.Get("text"), "")))
		return
	}

	inline, inlineOK := asObject(pyOr(part.Get("inlineData"), part.Get("inline_data")))
	inlineOK = inlineOK && truthy(inline)
	fileData, fileOK := asObject(pyOr(part.Get("fileData"), part.Get("file_data")))
	var media *Object
	if inlineOK {
		media = inline
	} else if fileOK {
		media = fileData
	}
	if media != nil {
		e.media(part, media, inlineOK, fileData, s)
		return
	}

	switch {
	case part.Has("functionCall") || part.Has("function_call"):
		e.bd.Text += e.text(toJSONText(pyOr(part.Get("functionCall"), part.Get("function_call"))))
	case part.Has("functionResponse") || part.Has("function_response"):
		e.bd.Text += e.text(toJSONText(pyOr(part.Get("functionResponse"), part.Get("function_response"))))
	case part.Has("executableCode") || part.Has("codeExecutionResult"):
		e.bd.Text += e.text(toJSONText(part))
	}
}

func (e *geminiEstimator) media(part, media *Object, isInline bool, fileData *Object, s Settings) {
	mime := mimeOf(media)
	switch {
	case strings.HasPrefix(mime, "image/"):
		var size *Size
		if isInline {
			size = sizePtr(SizeFromBase64(str(firstPresent(media, "data", ""))))
		} else {
			uri := str(pyOr(fileData.Get("fileUri"), fileData.Get("file_uri"), ""))
			if hasAnyPrefix(uri, "http://", "https://") && !strings.Contains(uri, "generativelanguage.googleapis.com") {
				size = sizePtr(e.c.FetchImageSize(uri))
			}
		}
		if size == nil {
			e.c.Warn("Image size unknown; counted as a single 258-token tile.")
		}
		e.bd.Image += GeminiImageTokens(size)

	case strings.HasPrefix(mime, "video/"):
		e.videoParts++
		duration, ok := videoDurationFromPart(part)
		if !ok && e.c.VideoDuration != nil {
			duration, ok = *e.c.VideoDuration, true
		}
		if !ok {
			e.c.Warn("Video duration not found in request (videoMetadata.startOffset/endOffset); " +
				"video tokens counted as 0. Pass ?video_duration=<seconds> or a top-level " +
				"\"video_duration\" field to include it.")
			return
		}
		perSecond := s.GeminiVideoTokensPerSecond
		if fps, ok := videoFPS(part); ok {
			perSecond += geminiFrameTokens * (fps - 1.0)
		}
		e.bd.Video += int(math.Ceil(duration * math.Max(perSecond, 0)))

	case strings.HasPrefix(mime, "audio/"):
		duration, ok := videoDurationFromPart(part)
		if !ok {
			e.c.Warn("Audio duration unknown; audio counted as 0.")
			return
		}
		e.bd.Audio += int(math.Ceil(duration * s.GeminiAudioTokensPerSecond))

	case mime == "application/pdf":
		e.c.Warn("PDF inputs are not counted locally (configure GEMINI_API_KEY); ~258 tokens/page.")

	case strings.HasPrefix(mime, "text/") && isInline:
		raw := DecodeBase64(str(firstPresent(media, "data", "")))
		e.bd.Text += e.text(strings.ToValidUTF8(string(raw), ""))

	default:
		e.c.Warn("Unsupported media type '" + mime + "' not counted.")
	}
}

func geminiContents(body *Object) []any {
	switch c := body.Get("contents").(type) {
	case *Object:
		return []any{c}
	case []any:
		return c
	}
	return nil
}

func estimateGemini(body *Object, c *Context) localEstimate {
	model := body.Get("model")
	if m, ok := asString(model); ok && strings.HasPrefix(m, "models/") {
		model = strings.TrimPrefix(m, "models/")
	}
	s := c.Settings
	bd := &Breakdown{}
	e := &geminiEstimator{c: c, bd: bd}

	switch si := pyOr(body.Get("systemInstruction"), body.Get("system_instruction")).(type) {
	case *Object:
		parts, _ := asList(pyOr(si.Get("parts"), []any{}))
		for _, p := range parts {
			e.part(p)
		}
	case string:
		bd.Text += e.text(si)
	}

	for _, content := range geminiContents(body) {
		co, ok := asObject(content)
		if !ok {
			continue
		}
		bd.Overhead += s.GeminiTokensPerMessage
		parts, _ := asList(pyOr(co.Get("parts"), []any{}))
		for _, p := range parts {
			e.part(p)
		}
	}

	if tools := body.Get("tools"); truthy(tools) {
		bd.Tools += e.text(toJSONText(tools))
	}

	if c.VideoDuration != nil && e.videoParts > 1 {
		c.Warn("video_duration was applied to every video part without its own metadata.")
	}

	return localEstimate{model: model, breakdown: *bd, maxOutput: geminiMaxOutputTokens(body)}
}
