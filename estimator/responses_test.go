package estimator

import "testing"

// A Responses API body costs the same as the equivalent Chat Completions body.
func TestResponsesMatchesChat(t *testing.T) {
	pairs := [][2]string{
		{`{"model":"gpt-4o","input":"今天是星期几？"}`,
			`{"model":"gpt-4o","messages":[{"role":"user","content":"今天是星期几？"}]}`},
		{`{"model":"gpt-4o","instructions":"Be brief.","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`,
			`{"model":"gpt-4o","messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"hi"}]}`},
		{`{"model":"gpt-4o","input":[{"type":"function_call","name":"shell","arguments":"{\"command\":[\"ls\"]}","call_id":"c"},{"type":"function_call_output","call_id":"c","output":"a.txt"}]}`,
			`{"model":"gpt-4o","messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"shell","arguments":"{\"command\":[\"ls\"]}"}}]},{"role":"tool","content":"a.txt"}]}`},
	}
	for _, p := range pairs {
		r := mustEstimate(t, p[0], Options{})
		c := mustEstimate(t, p[1], Options{})
		if r.Provider != "openai" || r.InputTokens != c.InputTokens || r.InputTokens == 0 {
			t.Errorf("responses %d (%s) vs chat %d for %s", r.InputTokens, r.Provider, c.InputTokens, p[0])
		}
	}
}

// Real gateway usage (OpenToken /v1/responses, 2026-12-23).
func TestResponsesMeasured(t *testing.T) {
	for body, want := range map[string]int{
		`{"model":"gpt-4o","input":"a"}`:                                        8,
		`{"model":"gpt-5.6-sol","input":"a"}`:                                   7,
		`{"model":"gpt-4o","input":"今天是星期几？"}`:                                  12,
		`{"model":"gpt-5.6-sol","input":"今天是星期几？"}`:                             11,
		`{"model":"gpt-5.6-sol","instructions":"You are concise.","input":"a"}`: 15,
	} {
		if got := mustEstimate(t, body, Options{}).InputTokens; got != want {
			t.Errorf("%s: got %d want %d", body, got, want)
		}
	}
}

// Hosted tools are billed by a hidden prompt, not by their JSON.
func TestResponsesBuiltinTools(t *testing.T) {
	for body, want := range map[string]int{
		`{"model":"gpt-5.6-sol","input":"a","tools":[{"type":"web_search"}]}`:       4443,
		`{"model":"gpt-4o","input":"a","tools":[{"type":"web_search_preview"}]}`:    318,
		`{"model":"gpt-5.6-sol","input":"a","tools":[{"type":"image_generation"}]}`: 349,
	} {
		if got := mustEstimate(t, body, Options{}).InputTokens; got != want {
			t.Errorf("%s: got %d want %d", body, got, want)
		}
	}
}

// Image-only cost on gpt-5.6-sol (real usage with the image minus without),
// from images in a real Codex desktop request, 2026-12-23.
func TestGPT5HiresImages(t *testing.T) {
	cases := []struct {
		w, h   float64
		detail string
		want   int
	}{
		{730, 374, "original", 332}, {1178, 182, "auto", 267}, {1258, 200, "high", 337},
		{1564, 224, "original", 412}, {1702, 162, "original", 389},
		{1170, 2532, "original", 3553}, {1170, 2532, "auto", 3553}, {1170, 2532, "high", 2305},
		{800, 600, "auto", 570},
	}
	for _, c := range cases {
		got := gpt5HiresImageTokens(c.w, c.h, c.detail)
		if d := got - c.want; d < -1 || d > 1 {
			t.Errorf("%vx%v %s: got %d want %d", c.w, c.h, c.detail, got, c.want)
		}
	}
	if !gpt5HiresRe.MatchString("gpt-5.6-sol") || !gpt5HiresRe.MatchString("gpt-6.1-sol") || gpt5HiresRe.MatchString("gpt-5") || gpt5HiresRe.MatchString("gpt-5-mini") {
		t.Error("gpt5HiresRe")
	}
}

func TestResponsesReasoningAndSearchCall(t *testing.T) {
	enc := make([]byte, 3540)
	for i := range enc {
		enc[i] = 'A'
	}
	body := `{"model":"gpt-5.6-sol","input":[{"type":"reasoning","summary":[],"encrypted_content":"` + string(enc) + `"},{"role":"user","content":"a"}]}`
	if got := mustEstimate(t, body, Options{}).Breakdown.Overhead; got < 100 || got > 115 {
		t.Errorf("reasoning overhead %d, want ~100 + framing", got)
	}
	body = `{"model":"gpt-5.6-sol","input":[{"type":"web_search_call","status":"completed","action":{"type":"search","query":"x"}},{"role":"user","content":"a"}]}`
	if got := mustEstimate(t, body, Options{}).Breakdown.Tools; got != 4436 {
		t.Errorf("web_search_call hidden prompt %d", got)
	}
}

// Tool prompts measured via the gateway on 2026-12-24.
func TestToolPrompts(t *testing.T) {
	tool := `[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]`
	for _, choice := range []string{``, `,"tool_choice":{"type":"any"}`} {
		got := mustEstimate(t, `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"a"}],"tools":`+tool+choice+`}`, Options{}).InputTokens
		if d := got - 361; d < -5 || d > 5 {
			t.Errorf("claude 1 tool%s: got %d, real 361", choice, got)
		}
	}
	fn := `[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`
	got := mustEstimate(t, `{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"a"}],"tools":`+fn+`}`, Options{}).InputTokens
	if d := got - 122; d < -3 || d > 3 {
		t.Errorf("gpt-5.6-sol 1 tool: got %d, real 122", got)
	}
}
