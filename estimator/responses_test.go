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
