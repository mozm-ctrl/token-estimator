package estimator

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"
)

// calibration.json holds text samples with real input token counts per model
// ("tokens") and where each count came from ("source"). scripts/calibrate.py
// measures them and fits the CLAUDE_* / GEMINI_* coefficients; these tests
// check the estimator against them.

type calibrationSample struct {
	ID       string            `json:"id"`
	Category string            `json:"category"`
	Text     string            `json:"text"`
	Messages []calibrationMsg  `json:"messages"`
	Tokens   map[string]int    `json:"tokens"`
	Source   map[string]string `json:"source"`
}

type calibrationMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func loadCalibration(t *testing.T) []calibrationSample {
	t.Helper()
	data, err := os.ReadFile("testdata/calibration.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Samples []calibrationSample `json:"samples"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	return doc.Samples
}

func (s calibrationSample) msgs() []calibrationMsg {
	if s.Messages != nil {
		return s.Messages
	}
	return []calibrationMsg{{"user", s.Text}}
}

// body renders the sample as a native request for the model's provider.
func (s calibrationSample) body(model string) []byte {
	var v map[string]any
	if provider := providerForModel(model); provider == "gemini" {
		var contents []any
		for _, m := range s.msgs() {
			role := m.Role
			if role == "assistant" {
				role = "model"
			}
			contents = append(contents, map[string]any{"role": role, "parts": []any{map[string]any{"text": m.Content}}})
		}
		v = map[string]any{"model": model, "contents": contents}
	} else {
		v = map[string]any{"model": model, "max_tokens": 1, "messages": s.msgs()}
	}
	b, _ := json.Marshal(v)
	return b
}

func providerForModel(model string) string {
	switch {
	case len(model) >= 6 && model[:6] == "claude":
		return "claude"
	case len(model) >= 6 && model[:6] == "gemini":
		return "gemini"
	}
	return "openai"
}

// legacySettings reproduces the estimates before calibration:
// 1 token per CJK char + 1 per 4 other chars; Claude adds 3 per message.
func legacySettings() Settings {
	s := testSettings()
	old := TextCoefficients{CJKTokensPerChar: 1, OtherCharsPerToken: 4}
	s.ClaudeText, s.GeminiText = old, old
	s.ClaudeTokensPerMessage, s.ClaudeTokensPerRequest = 3, 0
	s.GeminiTokensPerMessage = 0
	return s
}

type mapeResult struct {
	perCat map[string]float64
	all    float64
	n      int
}

func calibrationMAPE(t *testing.T, samples []calibrationSample, model string, s Settings) mapeResult {
	t.Helper()
	sum := map[string]float64{}
	cnt := map[string]int{}
	total, n := 0.0, 0
	for _, smp := range samples {
		real, ok := smp.Tokens[model]
		if !ok {
			continue
		}
		res, err := EstimateJSON(context.Background(), smp.body(model), Options{Provider: providerForModel(model), Settings: &s})
		if err != nil {
			t.Fatalf("%s: %v", smp.ID, err)
		}
		e := math.Abs(float64(res.InputTokens-real)) / float64(real)
		sum[smp.Category] += e
		cnt[smp.Category]++
		total += e
		n++
	}
	out := mapeResult{perCat: map[string]float64{}, n: n}
	for k, v := range sum {
		out.perCat[k] = 100 * v / float64(cnt[k])
	}
	if n > 0 {
		out.all = 100 * total / float64(n)
	}
	return out
}

func TestCalibrationSamples(t *testing.T) {
	samples := loadCalibration(t)
	perCat := map[string]int{}
	for _, s := range samples {
		for _, m := range []string{"claude-opus-5-5", "gemini-3.6-flash", "gpt-4o"} {
			if s.Tokens[m] <= 0 || s.Source[m] == "" {
				t.Fatalf("%s: missing tokens or source for %s", s.ID, m)
			}
		}
		perCat[s.Category]++
	}
	for _, cat := range []string{"zh_short", "zh_long", "en_short", "en_long", "mixed", "json_pretty", "json_compact", "code"} {
		if perCat[cat] < 5 {
			t.Errorf("category %s has %d samples, want at least 5", cat, perCat[cat])
		}
	}
}

// Each calibrated model: overall MAPE within maxAll, every category within
// maxCat, and better than before calibration. The per-category bound is
// looser for Gemini because short Chinese strings (1-13 tokens) swing a lot
// in relative terms; the fitted model gets them within a couple of tokens.
func TestCalibrationAccuracy(t *testing.T) {
	samples := loadCalibration(t)
	cases := []struct {
		model          string
		maxAll, maxCat float64
	}{
		{"claude-opus-5-5", 15, 20},
		{"gemini-3.6-flash", 15, 35},
		{"gemini-3.8-flash", 15, 35},
		{"gemini-3.1-flash-lite", 15, 35},
	}
	for _, c := range cases {
		t.Run(c.model, func(t *testing.T) {
			before := calibrationMAPE(t, samples, c.model, legacySettings())
			after := calibrationMAPE(t, samples, c.model, testSettings())
			if after.n == 0 {
				t.Fatalf("no samples measured for %s", c.model)
			}
			logTable(t, before, after)
			for cat, v := range after.perCat {
				if v > c.maxCat {
					t.Errorf("category %s MAPE %.1f%% > %.0f%%", cat, v, c.maxCat)
				}
			}
			if after.all > c.maxAll {
				t.Errorf("overall MAPE %.1f%% > %.0f%%", after.all, c.maxAll)
			}
			if after.all >= before.all {
				t.Errorf("calibrated MAPE %.1f%% is not better than legacy %.1f%%", after.all, before.all)
			}
		})
	}
}

// OpenAI is counted exactly with tiktoken and was not changed. Real gateway
// usage for gpt-4o and gpt-4.1 must keep matching exactly.
func TestCalibrationOpenAIExact(t *testing.T) {
	samples := loadCalibration(t)
	for _, model := range []string{"gpt-4o", "gpt-4.1"} {
		r := calibrationMAPE(t, samples, model, testSettings())
		if r.n == 0 {
			t.Fatalf("no samples measured for %s", model)
		}
		t.Logf("%s: %d samples, MAPE %.2f%%", model, r.n, r.all)
		if r.all != 0 {
			s := testSettings()
			for _, smp := range samples {
				res, _ := EstimateJSON(context.Background(), smp.body(model), Options{Provider: "openai", Settings: &s})
				if real, ok := smp.Tokens[model]; ok && res.InputTokens != real {
					t.Errorf("%s %s: estimate %d, real %d", model, smp.ID, res.InputTokens, real)
				}
			}
		}
	}
}

func logTable(t *testing.T, before, after mapeResult) {
	cats := make([]string, 0, len(after.perCat))
	for k := range after.perCat {
		cats = append(cats, k)
	}
	sort.Strings(cats)
	t.Logf("%-14s %8s %8s", "category", "before", "after")
	for _, c := range cats {
		t.Logf("%-14s %7.1f%% %7.1f%%", c, before.perCat[c], after.perCat[c])
	}
	t.Logf("%-14s %7.1f%% %7.1f%%", "all", before.all, after.all)
}

func TestClaudeClassCoefficientsFromEnv(t *testing.T) {
	for k, v := range map[string]string{
		"CLAUDE_CJK_TOKENS_PER_CHAR": "1", "CLAUDE_WORD_TOKENS_PER_WORD": "1",
		"CLAUDE_LETTER_TOKENS_PER_CHAR": "0", "CLAUDE_DIGIT_TOKENS_PER_CHAR": "1",
		"CLAUDE_SYMBOL_TOKENS_PER_CHAR": "1", "CLAUDE_SPACE_TOKENS_PER_CHAR": "0",
		"CLAUDE_NEWLINE_TOKENS_PER_CHAR": "10", "CLAUDE_TOKENS_PER_MESSAGE": "0",
		"CLAUDE_TOKENS_PER_REQUEST": "0",
	} {
		t.Setenv(k, v)
	}
	s := testSettings()
	// 2 words + 2 CJK + 3 digits + 2 symbols + 1 newline*10 = 19
	res := mustEstimate(t, `{"model":"claude-x","messages":[{"role":"user","content":"hello world 你好 123 {}\n"}]}`,
		Options{Settings: &s})
	if res.InputTokens != 19 || res.Breakdown.Overhead != 0 {
		t.Fatalf("unexpected %+v", res)
	}
}

func TestGeminiClassCoefficientsFromEnv(t *testing.T) {
	for k, v := range map[string]string{
		"GEMINI_CJK_TOKENS_PER_CHAR": "2", "GEMINI_WORD_TOKENS_PER_WORD": "1",
		"GEMINI_LETTER_TOKENS_PER_CHAR": "0", "GEMINI_DIGIT_TOKENS_PER_CHAR": "0",
		"GEMINI_SYMBOL_TOKENS_PER_CHAR": "0", "GEMINI_SPACE_TOKENS_PER_CHAR": "0",
		"GEMINI_NEWLINE_TOKENS_PER_CHAR": "0", "GEMINI_TOKENS_PER_MESSAGE": "1",
		// Claude settings must not leak into Gemini.
		"CLAUDE_CJK_TOKENS_PER_CHAR": "100",
	} {
		t.Setenv(k, v)
	}
	s := testSettings()
	// 2 words + 2 CJK*2 = 6, plus 1 per message
	res := mustEstimate(t, `{"model":"gemini-x","contents":[{"parts":[{"text":"hello world 你好"}]}]}`, Options{Settings: &s})
	if res.Breakdown.Text != 6 || res.Breakdown.Overhead != 1 {
		t.Fatalf("unexpected %+v", res.Breakdown)
	}
	t.Setenv("GEMINI_OTHER_CHARS_PER_TOKEN", "4") // old formula: 12 other chars / 4 + 2 CJK * 2
	s = testSettings()
	res = mustEstimate(t, `{"model":"gemini-x","contents":[{"parts":[{"text":"hello world 你好"}]}]}`, Options{Settings: &s})
	if res.Breakdown.Text != 7 {
		t.Fatalf("legacy formula: unexpected %+v", res.Breakdown)
	}
}

func TestCountCharClasses(t *testing.T) {
	got := CountCharClasses("Hi, 世界! x1\n\té")
	want := CharClasses{CJK: 2, Letters: 4, Words: 3, Digits: 1, Symbols: 2, Spaces: 3, Newlines: 1}
	if got != want {
		t.Fatalf("got %+v want %+v", got, want)
	}
}
