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
	profile    geminiMediaProfile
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
	var raw []byte // decoded inline payload, if any
	if isInline && (strings.HasPrefix(mime, "video/") || strings.HasPrefix(mime, "audio/")) {
		raw = DecodeBase64(str(firstPresent(media, "data", "")))
	}
	switch {
	case strings.HasPrefix(mime, "image/"):
		if e.profile.ImageTokens > 0 {
			e.bd.Image += e.profile.ImageTokens
			return
		}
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
		e.bd.Video += e.videoTokens(part, raw, s)

	case strings.HasPrefix(mime, "audio/"):
		e.bd.Audio += e.audioTokens(part, raw, s)

	case mime == "application/pdf":
		e.c.Warn("PDF inputs are not counted locally (configure GEMINI_API_KEY); ~258 tokens/page.")

	case strings.HasPrefix(mime, "text/") && isInline:
		raw := DecodeBase64(str(firstPresent(media, "data", "")))
		e.bd.Text += e.text(strings.ToValidUTF8(string(raw), ""))

	default:
		e.c.Warn("Unsupported media type '" + mime + "' not counted.")
	}
}

// mediaDuration picks the video/audio length: videoMetadata offsets first,
// then the file's own MP4/MOV header, then ?video_duration / body video_duration.
func (e *geminiEstimator) mediaDuration(part *Object, raw []byte, useOverride bool) (video, audio float64, ok bool) {
	if d, ok := videoDurationFromPart(part); ok {
		return d, d, true
	}
	if info, ok := MP4Info(raw); ok {
		return info.VideoSeconds, info.AudioSeconds, true
	}
	if useOverride && e.c.VideoDuration != nil {
		return *e.c.VideoDuration, *e.c.VideoDuration, true
	}
	return 0, 0, false
}

func (e *geminiEstimator) videoTokens(part *Object, raw []byte, s Settings) int {
	p := e.profile
	_, clipped := videoDurationFromPart(part)
	fps, hasFPS := videoFPS(part)
	// Byte-billed models: size of the inline file, unless the request trims or
	// resamples the video (then the file size says nothing about what is sent).
	if p.VideoBytesPerToken > 0 && len(raw) > 0 && !clipped && !hasFPS {
		return int(math.Max(math.Ceil(float64(len(raw))/p.VideoBytesPerToken), p.VideoMinTokens))
	}
	video, audio, ok := e.mediaDuration(part, raw, true)
	if !ok {
		e.c.Warn("Video duration unknown (no videoMetadata offsets, not an inline MP4/MOV); " +
			"video tokens counted as 0. Pass ?video_duration=<seconds> or a top-level " +
			"\"video_duration\" field to include it.")
		return 0
	}
	perSecond, audioPerSecond := p.VideoTokensPerSecond, p.VideoAudioTokensPerSecond
	if p.VideoBytesPerToken > 0 || p.VideoTokensPerSecond == 0 {
		// Legacy (Gemini 2.x) published rate, or a byte-billed model without the bytes.
		perSecond, audioPerSecond = s.GeminiVideoTokensPerSecond, 0
		if p.VideoBytesPerToken > 0 {
			e.c.Warn("This Gemini model bills video by file size; without inline data the " +
				"estimate falls back to the per-second rate and may be far off.")
		}
	}
	if hasFPS {
		perSecond += geminiFrameTokens * (fps - 1.0)
	}
	return int(math.Ceil(video*math.Max(perSecond, 0) + audio*audioPerSecond))
}

func (e *geminiEstimator) audioTokens(part *Object, raw []byte, s Settings) int {
	p := e.profile
	_, clipped := videoDurationFromPart(part)
	if p.AudioBytesPerToken > 0 && len(raw) > 0 && !clipped {
		return int(math.Ceil(float64(len(raw)) / p.AudioBytesPerToken))
	}
	_, audio, ok := e.mediaDuration(part, raw, false)
	if !ok {
		e.c.Warn("Audio duration unknown; audio counted as 0.")
		return 0
	}
	rate := s.GeminiAudioTokensPerSecond
	if p.AudioTokensPerSecond > 0 {
		rate = p.AudioTokensPerSecond
	}
	return int(math.Ceil(audio * rate))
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
	e := &geminiEstimator{c: c, bd: bd, profile: geminiMediaProfileFor(str(pyOr(model, "")), s)}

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

	// OpenAI-compatible body (`messages`) sent to a Gemini model, as through
	// a gateway's /v1/chat/completions.
	if msgs, ok := asList(body.Get("messages")); ok && len(geminiContents(body)) == 0 {
		for _, m := range msgs {
			if msg, ok := asObject(m); ok {
				bd.Overhead += s.GeminiTokensPerMessage
				e.chatContent(msg.Get("content"))
			}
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

// chatContent counts one OpenAI-style message content for a Gemini model.
// Media arrive as data URLs in image_url / file parts (gateways route video
// and audio through those), or as input_audio.
func (e *geminiEstimator) chatContent(content any) {
	switch x := content.(type) {
	case nil:
	case string:
		e.bd.Text += e.text(x)
	case []any:
		for _, p := range x {
			if s, ok := asString(p); ok {
				e.bd.Text += e.text(s)
				continue
			}
			part, ok := asObject(p)
			if !ok {
				continue
			}
			switch str(part.Get("type")) {
			case "text", "input_text":
				e.bd.Text += e.text(str(pyOr(part.Get("text"), "")))
			case "image_url", "input_image", "video_url", "file", "input_file":
				e.chatMedia(chatPartURL(part))
			case "input_audio":
				a, _ := asObject(pyOr(part.Get("input_audio"), NewObject()))
				format := strings.ToLower(str(pyOr(a.Get("format"), "wav")))
				e.inlineMedia("audio/"+format, str(pyOr(a.Get("data"), "")))
			default:
				e.bd.Text += e.text(toJSONText(part))
			}
		}
	default:
		e.bd.Text += e.text(toJSONText(content))
	}
}

func chatPartURL(part *Object) string {
	for _, key := range []string{"image_url", "video_url", "file", "input_file"} {
		switch v := part.Get(key).(type) {
		case string:
			return v
		case *Object:
			return str(pyOr(v.Get("url"), v.Get("file_data"), ""))
		}
	}
	return str(pyOr(part.Get("url"), part.Get("file_data"), ""))
}

func (e *geminiEstimator) chatMedia(url string) {
	if mime, data, ok := ParseDataURL(url); ok {
		e.inlineMedia(mime, data)
		return
	}
	fd := NewObject()
	fd.Set("fileUri", url)
	fd.Set("mimeType", guessMIME(url))
	part := NewObject()
	part.Set("fileData", fd)
	e.part(part)
}

func (e *geminiEstimator) inlineMedia(mime, data string) {
	if mime == "" {
		mime = "image/png"
	}
	inline := NewObject()
	inline.Set("mimeType", mime)
	inline.Set("data", data)
	part := NewObject()
	part.Set("inlineData", inline)
	e.part(part)
}

// guessMIME infers a media type from a URL's extension (images by default).
func guessMIME(url string) string {
	u := strings.ToLower(url)
	if i := strings.IndexAny(u, "?#"); i >= 0 {
		u = u[:i]
	}
	for ext, mime := range map[string]string{
		".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".mkv": "video/x-matroska",
		".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav", ".ogg": "audio/ogg", ".flac": "audio/flac",
		".pdf": "application/pdf",
	} {
		if strings.HasSuffix(u, ext) {
			return mime
		}
	}
	return "image/jpeg"
}
