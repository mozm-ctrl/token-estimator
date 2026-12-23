package estimator

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"testing"
)

// ---------------------------------------------------------------- helpers ---

func pngBytes(w, h int) []byte {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	img.Set(0, 0, color.RGBA{200, 30, 30, 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		panic(err)
	}
	return buf.Bytes()
}

func pngB64(w, h int) string { return base64.StdEncoding.EncodeToString(pngBytes(w, h)) }

func jpegBytes(w, h int) []byte {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, image.NewRGBA(image.Rect(0, 0, w, h)), nil); err != nil {
		panic(err)
	}
	return buf.Bytes()
}

func mustEstimate(t *testing.T, body string, opts Options) *Result {
	t.Helper()
	if opts.Settings == nil {
		s := testSettings()
		opts.Settings = &s
	}
	res, err := EstimateJSON(context.Background(), []byte(body), opts)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func count(model, text string) int { return CountOpenAIText(text, model) }

// cookbook is the reference from OpenAI's "How to count tokens with tiktoken".
func cookbook(model string, messages []map[string]string) int {
	n := 0
	for _, m := range messages {
		n += 3
		for k, v := range m {
			n += count(model, v)
			if k == "name" {
				n++
			}
		}
	}
	return n + 3
}

// ------------------------------------------------------------- detection ---

func TestDetectProvider(t *testing.T) {
	cases := []struct{ body, want string }{
		{`{"contents":[{"parts":[{"text":"hi"}]}]}`, "gemini"},
		{`{"model":"x","system":"s","messages":[{"role":"user","content":"hi"}]}`, "claude"},
		{`{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"u"}}]}]}`, "claude"},
		{`{"messages":[{"role":"system","content":"s"},{"role":"user","content":"hi"}]}`, "openai"},
		{`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"u"}}]}]}`, "openai"},
		{`{"model":"gpt-4o-mini","messages":[{"role":"user","content":"你好"}]}`, "openai"},
		{`{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":"hi"}]}`, "claude"},
		{`{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}]}`, "gemini"},
		{`{"messages":[],"tools":[{"name":"t","input_schema":{}}]}`, "claude"},
	}
	for _, c := range cases {
		v, err := ParseJSON([]byte(c.body))
		if err != nil {
			t.Fatal(err)
		}
		if got := DetectProvider(v.(*Object)); got != c.want {
			t.Errorf("%s: got %s want %s", c.body, got, c.want)
		}
	}
}

func TestProviderOverride(t *testing.T) {
	res := mustEstimate(t, `{"model":"x","messages":[{"role":"user","content":"hello"}]}`, Options{Provider: "anthropic"})
	if res.Provider != "claude" {
		t.Fatalf("got %s", res.Provider)
	}
	s := testSettings()
	_, err := EstimateJSON(context.Background(), []byte(`{}`), Options{Provider: "nope", Settings: &s})
	if _, ok := err.(*ErrUnknownProvider); !ok {
		t.Fatalf("want ErrUnknownProvider, got %v", err)
	}
}

// ---------------------------------------------------------------- OpenAI ---

func TestOpenAIIssueExample(t *testing.T) {
	res := mustEstimate(t, `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"你好"}],"temperature":0.7}`, Options{})
	if res.Provider != "openai" || res.Model != "gpt-4o-mini" || res.Method != MethodLocal {
		t.Fatalf("unexpected %+v", res)
	}
	want := cookbook("gpt-4o-mini", []map[string]string{{"role": "user", "content": "你好"}})
	if res.InputTokens != 8 || want != 8 {
		t.Fatalf("input_tokens=%d cookbook=%d, want 8", res.InputTokens, want)
	}
	if res.Breakdown.Text != 1 || res.MaxOutputTokens != nil {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestOpenAIKnownTokenIDs(t *testing.T) {
	// tiktoken reference: "你好" is 1 token in o200k_base and 2 in cl100k_base.
	if n := count("gpt-4o", "你好"); n != 1 {
		t.Errorf("o200k 你好 = %d", n)
	}
	if n := count("gpt-4", "你好"); n != 2 {
		t.Errorf("cl100k 你好 = %d", n)
	}
	if n := count("gpt-4o", "<|endoftext|>"); n == 1 {
		t.Errorf("special tokens must be encoded as ordinary text")
	}
}

func TestOpenAITextMatchesCookbook(t *testing.T) {
	messages := []map[string]string{
		{"role": "system", "content": "You are a helpful assistant. 请用中文回答。"},
		{"role": "user", "name": "alice", "content": "What's the capital of France? 顺便讲个笑话。"},
		{"role": "assistant", "content": "Paris. 🥖"},
		{"role": "user", "content": "Thanks!"},
	}
	body := `{"model":"%s","max_tokens":256,"messages":[
		{"role":"system","content":"You are a helpful assistant. 请用中文回答。"},
		{"role":"user","name":"alice","content":"What's the capital of France? 顺便讲个笑话。"},
		{"role":"assistant","content":"Paris. 🥖"},
		{"role":"user","content":"Thanks!"}]}`
	for _, model := range []string{"gpt-4o", "gpt-4o-mini", "gpt-4", "gpt-3.5-turbo"} {
		res := mustEstimate(t, strings.Replace(body, "%s", model, 1), Options{})
		if want := cookbook(model, messages); res.InputTokens != want {
			t.Errorf("%s: got %d want %d", model, res.InputTokens, want)
		}
		if res.MaxOutputTokens == nil || *res.MaxOutputTokens != 256 {
			t.Errorf("%s: max_output_tokens=%v", model, res.MaxOutputTokens)
		}
	}
}

func TestOpenAITextAndImage(t *testing.T) {
	img := pngB64(1024, 1024)
	body := `{"model":"gpt-4o","max_completion_tokens":100,"messages":[{"role":"user","content":[
		{"type":"text","text":"What is in this image?"},
		{"type":"image_url","image_url":{"url":"data:image/png;base64,` + img + `","detail":"high"}},
		{"type":"image_url","image_url":{"url":"data:image/png;base64,` + img + `","detail":"low"}}]}]}`
	res := mustEstimate(t, body, Options{})
	// 1024x1024 -> 768x768 -> 2x2 tiles -> 85 + 4*170 = 765; low = 85
	if res.Breakdown.Image != 765+85 {
		t.Errorf("image=%d", res.Breakdown.Image)
	}
	if want := count("gpt-4o", "What is in this image?"); res.Breakdown.Text != want {
		t.Errorf("text=%d want %d", res.Breakdown.Text, want)
	}
	if res.MaxOutputTokens == nil || *res.MaxOutputTokens != 100 {
		t.Errorf("max_output_tokens=%v", res.MaxOutputTokens)
	}
}

func TestOpenAIToolsCounted(t *testing.T) {
	base := mustEstimate(t, `{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`, Options{})
	with := mustEstimate(t, `{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]}`, Options{})
	if with.Breakdown.Tools == 0 || with.InputTokens != base.InputTokens+with.Breakdown.Tools {
		t.Fatalf("base=%+v with=%+v", base, with)
	}
}

func TestOpenAIImageFormula(t *testing.T) {
	sz := func(w, h int) *Size { return &Size{w, h} }
	cases := []struct {
		size          *Size
		detail, model string
		want          int
	}{
		{sz(2048, 4096), "high", "gpt-4o", 1105}, // 768x1536 -> 2x3 tiles
		{sz(4096, 8192), "low", "gpt-4o", 85},
		{sz(1024, 1024), "high", "gpt-4o-mini", 2833 + 4*5667},
		{sz(1024, 1024), "low", "gpt-4o-mini", 2833},
		{sz(1024, 1024), "high", "gpt-4.1-mini", 1659}, // 32*32 patches * 1.62
		{nil, "auto", "gpt-4o", 765},
	}
	for _, c := range cases {
		if got := OpenAIImageTokens(c.size, c.detail, c.model); got != c.want {
			t.Errorf("%v %s %s: got %d want %d", c.size, c.detail, c.model, got, c.want)
		}
	}
}

// ---------------------------------------------------------------- Claude ---

func TestClaudeText(t *testing.T) {
	res := mustEstimate(t, `{"model":"claude-sonnet-4-5","max_tokens":1024,"system":"You are concise.",
		"messages":[{"role":"user","content":"你好，世界"}]}`, Options{})
	// "You are concise." = 3 words, 13 letters, 2 spaces, 1 symbol -> ceil(5.37) = 6
	// "你好，世界" = 5 CJK chars (，is full-width) * 1.1303 -> ceil(5.65) = 6
	// overhead = 6 per request + 2 per message
	if res.Provider != "claude" || res.Breakdown.Text != 12 || res.Breakdown.Overhead != 8 || res.InputTokens != 20 {
		t.Fatalf("unexpected %+v", res)
	}
	if res.MaxOutputTokens == nil || *res.MaxOutputTokens != 1024 {
		t.Fatalf("max_output_tokens=%v", res.MaxOutputTokens)
	}
}

func TestClaudeTextAndImage(t *testing.T) {
	body := `{"model":"claude-sonnet-4-5","max_tokens":512,"messages":[{"role":"user","content":[
		{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + pngB64(1000, 1000) + `"}},
		{"type":"text","text":"Describe this image"}]}]}`
	res := mustEstimate(t, body, Options{})
	if res.Breakdown.Image != 1334 || res.Breakdown.Text != 6 { // ceil(1e6/750) ; 3 words, 16 letters, 2 spaces
		t.Fatalf("unexpected %+v", res.Breakdown)
	}
}

func TestClaudeToolsAndCoefficients(t *testing.T) {
	t.Setenv("CLAUDE_OTHER_CHARS_PER_TOKEN", "2")
	s := testSettings()
	res := mustEstimate(t, `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":"abcd"}],
		"tools":[{"name":"t","description":"d","input_schema":{"type":"object"}}]}`, Options{Settings: &s})
	// CLAUDE_OTHER_CHARS_PER_TOKEN switches back to the two-coefficient formula: 4 chars / 2.
	if res.Breakdown.Text != 2 || res.Breakdown.Tools == 0 || res.Breakdown.Overhead != 6+2+346 {
		t.Fatalf("unexpected %+v", res.Breakdown)
	}
}

func TestClaudeImageFormula(t *testing.T) {
	cases := map[Size]int{{200, 200}: 54, {1092, 1092}: 1590, {1568, 100}: 210}
	for s, want := range cases {
		s := s
		if got := ClaudeImageTokens(&s); got != want {
			t.Errorf("%v: got %d want %d", s, got, want)
		}
	}
	if got := ClaudeImageTokens(&Size{4000, 3000}); got > 1600 {
		t.Errorf("cap exceeded: %d", got)
	}
	if got := ClaudeImageTokens(nil); got != 1600 {
		t.Errorf("unknown size: %d", got)
	}
}

// ---------------------------------------------------------------- Gemini ---

func TestGeminiText(t *testing.T) {
	res := mustEstimate(t, `{"model":"gemini-2.5-flash","systemInstruction":{"parts":[{"text":"Be brief."}]},
		"contents":[{"role":"user","parts":[{"text":"你好"}]}],"generationConfig":{"maxOutputTokens":200}}`, Options{})
	if res.Provider != "gemini" || res.Breakdown.Text != 5 || res.InputTokens != 5 { // "Be brief." ceil(2.27)=3 ; "你好" ceil(1.11)=2
		t.Fatalf("unexpected %+v", res)
	}
	if res.MaxOutputTokens == nil || *res.MaxOutputTokens != 200 {
		t.Fatalf("max_output_tokens=%v", res.MaxOutputTokens)
	}
}

func TestGeminiTextAndImage(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"Compare"},
		{"inline_data":{"mime_type":"image/png","data":"` + pngB64(300, 300) + `"}},
		{"inlineData":{"mimeType":"image/png","data":"` + pngB64(1600, 900) + `"}}]}]}`
	res := mustEstimate(t, body, Options{})
	// small: 258 ; big: 3x2 tiles -> 1548
	if res.Breakdown.Image != 258+1548 {
		t.Fatalf("image=%d", res.Breakdown.Image)
	}
}

func TestGeminiVideoFromMetadata(t *testing.T) {
	res := mustEstimate(t, `{"contents":[{"parts":[
		{"fileData":{"mimeType":"video/mp4","fileUri":"gs://bucket/v.mp4"},
		 "videoMetadata":{"startOffset":"10s","endOffset":"70s"}},
		{"text":"Summarize"}]}]}`, Options{})
	if res.Breakdown.Video != 60*263 || len(res.Warnings) != 0 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestGeminiVideoWithoutDuration(t *testing.T) {
	body := `{"contents":[{"parts":[{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"}}]}]}`
	res := mustEstimate(t, body, Options{})
	if res.Breakdown.Video != 0 || len(res.Warnings) != 1 || !strings.Contains(res.Warnings[0], "video_duration") {
		t.Fatalf("unexpected %+v", res)
	}
	d := 10.0
	res = mustEstimate(t, body, Options{VideoDuration: &d})
	if res.Breakdown.Video != 2630 || len(res.Warnings) != 0 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestGeminiImageFormula(t *testing.T) {
	cases := map[Size]int{{384, 384}: 258, {385, 100}: 258, {1536, 1536}: 4 * 258}
	for s, want := range cases {
		s := s
		if got := GeminiImageTokens(&s); got != want {
			t.Errorf("%v: got %d want %d", s, got, want)
		}
	}
}

// ------------------------------------------------------------ image header ---

func TestImageHeaders(t *testing.T) {
	var gifBuf bytes.Buffer
	if err := gif.Encode(&gifBuf, image.NewPaletted(image.Rect(0, 0, 123, 45), color.Palette{color.Black}), nil); err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		data []byte
		want Size
	}{
		"png":  {pngBytes(123, 45), Size{123, 45}},
		"jpeg": {jpegBytes(640, 480), Size{640, 480}},
		"gif":  {gifBuf.Bytes(), Size{123, 45}},
	}
	// Fixtures generated with Pillow (WebP variants, BMP, progressive JPEG).
	for file, want := range map[string]Size{
		"lossy.webp": {123, 45}, "lossless.webp": {123, 45}, "alpha.webp": {321, 54},
		"img.bmp": {123, 45}, "progressive.jpg": {640, 480},
	} {
		data, err := os.ReadFile("testdata/" + file)
		if err != nil {
			t.Fatal(err)
		}
		cases[file] = struct {
			data []byte
			want Size
		}{data, want}
	}
	for name, c := range cases {
		got, ok := ImageSizeFromBytes(c.data)
		if !ok || got != c.want {
			t.Errorf("%s: got %v ok=%v want %v", name, got, ok, c.want)
		}
	}
	if _, ok := ImageSizeFromBytes([]byte("not an image at all")); ok {
		t.Error("garbage parsed as image")
	}
}

func TestDecodeBase64Lenient(t *testing.T) {
	raw := pngBytes(7, 9)
	enc := base64.StdEncoding.EncodeToString(raw)
	variants := []string{
		enc,
		strings.TrimRight(enc, "="), // no padding
		enc[:20] + "\n" + enc[20:40] + "\r\n  " + enc[40:], // line breaks
		base64.URLEncoding.EncodeToString(raw),             // url-safe
	}
	for i, v := range variants {
		if got, ok := SizeFromBase64(v); !ok || got != (Size{7, 9}) {
			t.Errorf("variant %d: got %v ok=%v", i, got, ok)
		}
	}
}

func TestPyFloatRepr(t *testing.T) {
	cases := map[string]string{
		"0.7": "0.7", "1e5": "100000.0", "1.0": "1.0", "1e-7": "1e-07", "1e16": "1e+16",
		"1e15": "1000000000000000.0", "0.0001": "0.0001", "0.00001": "1e-05", "-0": "0",
		"-0.0": "-0.0", "123456789012345678": "123456789012345678", "2.5E3": "2500.0",
		"1.7976931348623157e308": "1.7976931348623157e+308",
	}
	for in, want := range cases {
		if got := pyNumber(in); got != want {
			t.Errorf("%s: got %s want %s", in, got, want)
		}
	}
}

// ------------------------------------------------- URL fetch / official API ---

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func mockClient(fn func(*http.Request) (int, []byte)) *http.Client {
	return &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		status, body := fn(r)
		return &http.Response{
			StatusCode: status,
			Body:       io.NopCloser(bytes.NewReader(body)),
			Header:     http.Header{"Content-Type": {"application/json"}},
			Request:    r,
		}, nil
	})}
}

const claudeBody = `{"model":"claude-sonnet-4-5","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`
const geminiBody = `{"model":"gemini-2.5-flash","contents":[{"parts":[{"text":"hi"}]}]}`

func TestClaudeOfficial(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "k")
	s := LoadSettings()
	var gotURL, gotKey, gotBody string
	client := mockClient(func(r *http.Request) (int, []byte) {
		gotURL, gotKey = r.URL.String(), r.Header.Get("x-api-key")
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		return 200, []byte(`{"input_tokens":42}`)
	})
	res := mustEstimate(t, claudeBody, Options{Provider: "claude", UseOfficial: true, Settings: &s, HTTPClient: client})
	if res.Method != MethodOfficial || res.InputTokens != 42 || res.LocalEstimate == nil {
		t.Fatalf("unexpected %+v", res)
	}
	if !strings.HasSuffix(gotURL, "/v1/messages/count_tokens") || gotKey != "k" {
		t.Fatalf("url=%s key=%s", gotURL, gotKey)
	}
	if strings.Contains(gotBody, "max_tokens") {
		t.Fatalf("count_tokens payload must not carry max_tokens: %s", gotBody)
	}
}

func TestGeminiOfficial(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "g")
	s := LoadSettings()
	client := mockClient(func(r *http.Request) (int, []byte) {
		if r.URL.Path != "/v1beta/models/gemini-2.5-flash:countTokens" {
			t.Errorf("path=%s", r.URL.Path)
		}
		if r.Header.Get("x-goog-api-key") != "g" {
			t.Errorf("missing api key header")
		}
		return 200, []byte(`{"totalTokens":7}`)
	})
	res := mustEstimate(t, geminiBody, Options{UseOfficial: true, Settings: &s, HTTPClient: client})
	if res.Method != MethodOfficial || res.InputTokens != 7 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestOfficialFailureFallsBack(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "k")
	s := LoadSettings()
	client := mockClient(func(*http.Request) (int, []byte) { return 500, []byte("boom") })
	res := mustEstimate(t, claudeBody, Options{Provider: "claude", UseOfficial: true, Settings: &s, HTTPClient: client})
	if res.Method != MethodLocal || len(res.Warnings) == 0 || !strings.Contains(res.Warnings[0], "fell back") {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestOfficialDisabled(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "k")
	s := LoadSettings()
	client := mockClient(func(*http.Request) (int, []byte) {
		t.Error("official API must not be called")
		return 200, []byte(`{"input_tokens":1}`)
	})
	res := mustEstimate(t, claudeBody, Options{Provider: "claude", UseOfficial: false, Settings: &s, HTTPClient: client})
	if res.Method != MethodLocal {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestOpenAIImageURLFetch(t *testing.T) {
	var calls int
	var mu sync.Mutex
	client := mockClient(func(*http.Request) (int, []byte) {
		mu.Lock()
		calls++
		mu.Unlock()
		return 200, jpegBytes(512, 512)
	})
	body := `{"model":"gpt-4o","messages":[{"role":"user","content":[
		{"type":"image_url","image_url":{"url":"https://x/y.jpg"}},
		{"type":"image_url","image_url":{"url":"https://x/y.jpg"}}]}]}`
	res := mustEstimate(t, body, Options{HTTPClient: client})
	if res.Breakdown.Image != 2*(85+170) || calls != 1 { // one 512 tile each, URL fetched once
		t.Fatalf("image=%d calls=%d", res.Breakdown.Image, calls)
	}
}

func TestImageURLFailureWarns(t *testing.T) {
	client := mockClient(func(*http.Request) (int, []byte) { return 404, nil })
	body := `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":[
		{"type":"image","source":{"type":"url","url":"https://x/y"}}]}]}`
	res := mustEstimate(t, body, Options{HTTPClient: client})
	if res.Breakdown.Image != 1600 || len(res.Warnings) == 0 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestImageFetchSizeLimit(t *testing.T) {
	t.Setenv("IMAGE_FETCH_MAX_BYTES", "1000")
	s := testSettings()
	client := mockClient(func(*http.Request) (int, []byte) { return 200, bytes.Repeat([]byte{0}, 5000) })
	body := `{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":"https://x/big"}]}]}`
	res := mustEstimate(t, body, Options{HTTPClient: client, Settings: &s})
	if !strings.Contains(strings.Join(res.Warnings, "|"), "exceeds size limit") {
		t.Fatalf("warnings=%v", res.Warnings)
	}
}

func TestConcurrentEstimates(t *testing.T) {
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res := mustEstimate(t, `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"你好"}]}`, Options{})
			if res.InputTokens != 8 {
				t.Errorf("got %d", res.InputTokens)
			}
		}()
	}
	wg.Wait()
}

// --- unrecognised formats, unsupported video, body video_duration --------- //

func TestUnrecognizedFormatIsError(t *testing.T) {
	s := testSettings()
	for _, body := range []string{
		`{}`,
		`{"foo":1}`,
		`{"model":"gpt-4o","prompt":"hi"}`,
		`{"model":"gpt-4o","messages":"hi"}`,
		`{"model":"gemini-2.5-flash","contents":"hi"}`,
	} {
		_, err := EstimateJSON(context.Background(), []byte(body), Options{Settings: &s})
		var want ErrUnrecognizedFormat
		if !errors.As(err, &want) {
			t.Errorf("%s: want ErrUnrecognizedFormat, got %v", body, err)
		}
	}
	// Still recognised: empty messages, Claude system-only, Gemini systemInstruction-only.
	for _, body := range []string{
		`{"model":"gpt-4o","messages":[]}`,
		`{"model":"claude-sonnet-4-5","system":"be brief"}`,
		`{"systemInstruction":{"parts":[{"text":"hi"}]}}`,
		`{"contents":{"parts":[{"text":"hi"}]}}`,
	} {
		if _, err := EstimateJSON(context.Background(), []byte(body), Options{Settings: &s}); err != nil {
			t.Errorf("%s: unexpected error %v", body, err)
		}
	}
}

func TestOpenAIVideoWarns(t *testing.T) {
	textOnly := mustEstimate(t, `{"model":"gpt-4o","messages":[{"role":"user","content":[
		{"type":"text","text":"What happens in this clip?"}]}]}`, Options{})
	for _, video := range []string{
		`{"type":"video_url","video_url":{"url":"https://example.com/v.mp4"}}`,
		`{"type":"input_video","video_url":"https://example.com/v.mp4"}`,
	} {
		res := mustEstimate(t, `{"model":"gpt-4o","messages":[{"role":"user","content":[
			{"type":"text","text":"What happens in this clip?"},`+video+`]}]}`, Options{})
		if res.InputTokens != textOnly.InputTokens || res.Breakdown.Video != 0 {
			t.Errorf("%s: video changed the count: %+v vs %+v", video, res.Breakdown, textOnly.Breakdown)
		}
		if len(res.Warnings) != 1 || !strings.Contains(res.Warnings[0], "OpenAI does not support video") {
			t.Errorf("%s: warnings %q", video, res.Warnings)
		}
	}
	if len(textOnly.Warnings) != 0 {
		t.Errorf("text-only request warned: %q", textOnly.Warnings)
	}
}

func TestClaudeVideoWarns(t *testing.T) {
	textOnly := mustEstimate(t, `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":[
		{"type":"text","text":"Describe"}]}]}`, Options{})
	for _, video := range []string{
		`{"type":"video","source":{"type":"url","url":"https://example.com/v.mp4"}}`,
		`{"type":"video_url","video_url":{"url":"https://example.com/v.mp4"}}`,
	} {
		res := mustEstimate(t, `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":[
			{"type":"text","text":"Describe"},`+video+`]}]}`, Options{})
		if res.Provider != "claude" || res.InputTokens != textOnly.InputTokens {
			t.Errorf("%s: got %s %+v, want claude %d", video, res.Provider, res.Breakdown, textOnly.InputTokens)
		}
		if len(res.Warnings) != 1 || !strings.Contains(res.Warnings[0], "Claude does not support video") {
			t.Errorf("%s: warnings %q", video, res.Warnings)
		}
	}
}

func TestGeminiVideoDurationInBody(t *testing.T) {
	const part = `{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"}}`
	for _, dur := range []string{`10`, `10.0`, `"10s"`} {
		res := mustEstimate(t, `{"video_duration":`+dur+`,"contents":[{"parts":[`+part+`]}]}`, Options{})
		if res.Breakdown.Video != 2630 || len(res.Warnings) != 0 {
			t.Errorf("video_duration=%s: %+v %q", dur, res.Breakdown, res.Warnings)
		}
	}
	// videoMetadata on the part wins over the body field.
	res := mustEstimate(t, `{"video_duration":10,"contents":[{"parts":[
		{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"},"videoMetadata":{"endOffset":"20s"}}]}]}`, Options{})
	if res.Breakdown.Video != 20*263 {
		t.Errorf("videoMetadata should win: %+v", res.Breakdown)
	}
	// The ?video_duration= option wins over the body field.
	q := 5.0
	res = mustEstimate(t, `{"video_duration":10,"contents":[{"parts":[`+part+`]}]}`, Options{VideoDuration: &q})
	if res.Breakdown.Video != 5*263 {
		t.Errorf("query option should win: %+v", res.Breakdown)
	}
	// Invalid values are rejected.
	s := testSettings()
	for _, dur := range []string{`-1`, `"abc"`, `true`} {
		_, err := EstimateJSON(context.Background(),
			[]byte(`{"video_duration":`+dur+`,"contents":[{"parts":[`+part+`]}]}`), Options{Settings: &s})
		var invalid *ErrInvalidField
		if !errors.As(err, &invalid) {
			t.Errorf("video_duration=%s: want ErrInvalidField, got %v", dur, err)
		}
	}
}
