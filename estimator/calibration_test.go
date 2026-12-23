package estimator

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"
)

// claude_calibration.json holds text samples with their real Claude input token
// counts (see "source" on each sample). scripts/calibrate.py measures them and
// fits the CLAUDE_* coefficients; this test checks the estimator against them.

type calibrationSample struct {
	ID       string           `json:"id"`
	Category string           `json:"category"`
	Text     string           `json:"text"`
	Messages []map[string]any `json:"messages"`
	Tokens   int              `json:"tokens"`
	Source   string           `json:"source"`
}

func loadCalibration(t *testing.T) []calibrationSample {
	t.Helper()
	data, err := os.ReadFile("testdata/claude_calibration.json")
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

func (s calibrationSample) body() []byte {
	msgs := s.Messages
	if msgs == nil {
		msgs = []map[string]any{{"role": "user", "content": s.Text}}
	}
	b, _ := json.Marshal(map[string]any{"model": "claude-opus-5-5", "max_tokens": 1, "messages": msgs})
	return b
}

// legacyClaudeSettings reproduces the estimate before calibration:
// 3 tokens per message, 1 token per CJK char, 1 token per 4 other chars.
func legacyClaudeSettings() Settings {
	s := testSettings()
	s.ClaudeText = TextCoefficients{CJKTokensPerChar: 1, OtherCharsPerToken: 4}
	s.ClaudeTokensPerMessage = 3
	s.ClaudeTokensPerRequest = 0
	return s
}

func calibrationMAPE(t *testing.T, samples []calibrationSample, s Settings) (map[string]float64, float64) {
	t.Helper()
	sum := map[string]float64{}
	n := map[string]int{}
	total := 0.0
	for _, smp := range samples {
		res, err := EstimateJSON(context.Background(), smp.body(), Options{Provider: "claude", Settings: &s})
		if err != nil {
			t.Fatalf("%s: %v", smp.ID, err)
		}
		e := math.Abs(float64(res.InputTokens-smp.Tokens)) / float64(smp.Tokens)
		sum[smp.Category] += e
		n[smp.Category]++
		total += e
	}
	out := map[string]float64{}
	for k, v := range sum {
		out[k] = 100 * v / float64(n[k])
	}
	return out, 100 * total / float64(len(samples))
}

func TestClaudeCalibrationSamples(t *testing.T) {
	samples := loadCalibration(t)
	perCat := map[string]int{}
	for _, s := range samples {
		if s.Tokens <= 0 || s.Source == "" {
			t.Fatalf("%s: missing tokens or source", s.ID)
		}
		perCat[s.Category]++
	}
	for _, cat := range []string{"zh_short", "zh_long", "en_short", "en_long", "mixed", "json_pretty", "json_compact", "code"} {
		if perCat[cat] < 5 {
			t.Errorf("category %s has %d samples, want at least 5", cat, perCat[cat])
		}
	}
}

// Overall MAPE must stay within 15%, and no category may be worse than 20%.
func TestClaudeCalibrationAccuracy(t *testing.T) {
	samples := loadCalibration(t)
	before, beforeAll := calibrationMAPE(t, samples, legacyClaudeSettings())
	after, afterAll := calibrationMAPE(t, samples, testSettings())

	cats := make([]string, 0, len(after))
	for k := range after {
		cats = append(cats, k)
	}
	sort.Strings(cats)
	t.Logf("%-14s %8s %8s", "category", "before", "after")
	for _, c := range cats {
		t.Logf("%-14s %7.1f%% %7.1f%%", c, before[c], after[c])
		if after[c] > 20 {
			t.Errorf("category %s MAPE %.1f%% > 20%%", c, after[c])
		}
	}
	t.Logf("%-14s %7.1f%% %7.1f%%", "all", beforeAll, afterAll)
	if afterAll > 15 {
		t.Errorf("overall MAPE %.1f%% > 15%%", afterAll)
	}
	if afterAll >= beforeAll {
		t.Errorf("calibrated MAPE %.1f%% is not better than legacy %.1f%%", afterAll, beforeAll)
	}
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

func TestCountCharClasses(t *testing.T) {
	got := CountCharClasses("Hi, 世界! x1\n\té")
	want := CharClasses{CJK: 2, Letters: 4, Words: 3, Digits: 1, Symbols: 2, Spaces: 3, Newlines: 1}
	if got != want {
		t.Fatalf("got %+v want %+v", got, want)
	}
}
