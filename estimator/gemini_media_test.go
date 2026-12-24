package estimator

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
)

// gemini_media.json records real Gemini prompt_tokens for video, audio and
// image inputs (see its "note"). The media files are not stored: each test
// case builds a fake MP4 with the same byte size and track durations, which
// is all the estimator looks at, and sends it as an OpenAI-style data URL,
// the same way it was measured.

type geminiMediaSample struct {
	File         string         `json:"file"`
	MIME         string         `json:"mime"`
	Bytes        int            `json:"bytes"`
	VideoSeconds *float64       `json:"video_seconds"`
	AudioSeconds *float64       `json:"audio_seconds"`
	PromptTokens map[string]int `json:"prompt_tokens"`
}

// box builds one ISO-BMFF box.
func box(typ string, body ...[]byte) []byte {
	payload := bytes.Join(body, nil)
	out := make([]byte, 8, 8+len(payload))
	binary.BigEndian.PutUint32(out, uint32(8+len(payload)))
	copy(out[4:], typ)
	return append(out, payload...)
}

func trakBox(handler string, seconds float64) []byte {
	const scale = 1000
	mdhd := make([]byte, 24)
	binary.BigEndian.PutUint32(mdhd[12:], scale)
	binary.BigEndian.PutUint32(mdhd[16:], uint32(math.Round(seconds*scale)))
	hdlr := make([]byte, 24)
	copy(hdlr[8:], handler)
	return box("trak", box("mdia", box("mdhd", mdhd), box("hdlr", hdlr)))
}

// fakeMP4 returns a parsable MP4 of exactly size bytes with the given tracks
// (0 = no such track).
func fakeMP4(size int, video, audio float64) []byte {
	var traks [][]byte
	if video > 0 {
		traks = append(traks, trakBox("vide", video))
	}
	if audio > 0 {
		traks = append(traks, trakBox("soun", audio))
	}
	head := append(box("ftyp", []byte("isom\x00\x00\x02\x00isomiso2mp41")), box("moov", traks...)...)
	pad := size - len(head) - 8
	if pad < 0 {
		pad = 0
	}
	return append(head, box("mdat", make([]byte, pad))...)
}

func TestMP4Info(t *testing.T) {
	info, ok := MP4Info(fakeMP4(5000, 11.31, 11.238))
	if !ok || math.Abs(info.VideoSeconds-11.31) > 1e-3 || math.Abs(info.AudioSeconds-11.238) > 1e-3 {
		t.Fatalf("got %+v %v", info, ok)
	}
	if _, ok := MP4Info([]byte("not a video at all")); ok {
		t.Fatal("garbage parsed as MP4")
	}
	if _, ok := MP4Info(nil); ok {
		t.Fatal("empty parsed as MP4")
	}
}

func geminiMediaBody(model, mime string, data []byte) []byte {
	url := "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data)
	b, _ := json.Marshal(map[string]any{"model": model, "max_tokens": 1, "messages": []any{
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}},
			map[string]any{"type": "text", "text": "hi"},
		}},
	}})
	return b
}

// Every measured Gemini media request must be estimated within 5% (and the
// mean within 2%). The text part "hi" is part of both numbers.
func TestGeminiMediaMatchesMeasurements(t *testing.T) {
	data, err := os.ReadFile("testdata/gemini_media.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Samples []geminiMediaSample `json:"samples"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	s := testSettings()
	total, n := 0.0, 0
	for _, smp := range doc.Samples {
		var payload []byte
		if strings.HasPrefix(smp.MIME, "image/") {
			payload = pngBytes(64, 64)
		} else {
			v, a := 0.0, 0.0
			if smp.VideoSeconds != nil {
				v = *smp.VideoSeconds
			}
			if smp.AudioSeconds != nil {
				a = *smp.AudioSeconds
			}
			payload = fakeMP4(smp.Bytes, v, a)
			if len(payload) != smp.Bytes {
				t.Fatalf("%s: fake size %d != %d", smp.File, len(payload), smp.Bytes)
			}
		}
		for model, real := range smp.PromptTokens {
			res, err := EstimateJSON(context.Background(), geminiMediaBody(model, smp.MIME, payload), Options{Provider: "gemini", Settings: &s})
			if err != nil {
				t.Fatal(err)
			}
			e := math.Abs(float64(res.InputTokens-real)) / float64(real)
			total += e
			n++
			t.Logf("%-24s %-40s est %5d real %5d  %+5.1f%%", model, smp.File, res.InputTokens, real, 100*float64(res.InputTokens-real)/float64(real))
			if e > 0.05 {
				t.Errorf("%s %s: estimate %d, real %d (%.1f%%)", model, smp.File, res.InputTokens, real, 100*e)
			}
		}
	}
	if n < 40 {
		t.Fatalf("only %d measurements", n)
	}
	mape := 100 * total / float64(n)
	t.Logf("Gemini media: %d measurements, MAPE %.2f%%", n, mape)
	if mape > 2 {
		t.Errorf("Gemini media MAPE %.2f%% > 2%%", mape)
	}
}

func TestGeminiMediaProfiles(t *testing.T) {
	s := testSettings()
	for model, want := range map[string]string{
		"gemini-3.6-flash": "bytes", "models/gemini-3.8-flash": "bytes", "gemini-4-neon": "bytes", "gemini-helium": "bytes",
		"gemini-3.1-flash-lite": "duration", "gemini-3-flash-preview": "duration", "gemini-3.1-pro-preview": "duration",
		"gemini-2.5-flash": "legacy", "gemini-1.5-pro": "legacy", "": "legacy",
	} {
		if got := geminiMediaProfileFor(model, s).Name; got != want {
			t.Errorf("%q: got %s want %s", model, got, want)
		}
	}
	t.Setenv("GEMINI_MEDIA_PROFILE", "duration")
	s = testSettings()
	if got := geminiMediaProfileFor("gemini-3.6-flash", s).Name; got != "duration" {
		t.Errorf("GEMINI_MEDIA_PROFILE override: got %s", got)
	}
}

// Native Gemini body: inline MP4 without videoMetadata now reads the duration
// from the file instead of counting 0.
func TestGeminiNativeVideoDurationFromFile(t *testing.T) {
	b64 := base64.StdEncoding.EncodeToString(fakeMP4(4000, 10, 0))
	body := `{"model":"gemini-2.5-flash","contents":[{"parts":[{"inlineData":{"mimeType":"video/mp4","data":"` + b64 + `"}}]}]}`
	res := mustEstimate(t, body, Options{})
	if res.Breakdown.Video != 2630 || len(res.Warnings) != 0 { // 10 s * 263
		t.Fatalf("unexpected %+v", res)
	}
	body = `{"model":"gemini-3.1-flash-lite","contents":[{"parts":[{"inlineData":{"mimeType":"video/mp4","data":"` + b64 + `"}}]}]}`
	if res := mustEstimate(t, body, Options{}); res.Breakdown.Video != 642 { // 10 s * 64.2
		t.Fatalf("duration profile: %+v", res.Breakdown)
	}
}

// Byte-billed models fall back to the per-second rate (with a warning) when
// only a file URI is given, and honour videoMetadata clipping.
func TestGeminiBytesProfileFallbacks(t *testing.T) {
	body := `{"model":"gemini-3.6-flash","contents":[{"parts":[{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"},
		"videoMetadata":{"startOffset":"0s","endOffset":"10s"}}]}]}`
	res := mustEstimate(t, body, Options{})
	if res.Breakdown.Video != 2630 || len(res.Warnings) == 0 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestGeminiChatBodyText(t *testing.T) {
	res := mustEstimate(t, `{"model":"gemini-3.6-flash","messages":[{"role":"user","content":"Hello there, how are you doing today?"}]}`, Options{})
	if res.Provider != "gemini" || res.Breakdown.Text == 0 {
		t.Fatalf("OpenAI-style Gemini body counted as %+v", res)
	}
}
