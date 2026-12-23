package estimator

import "testing"

// Image-only token cost measured on claude-opus-5-5 (and identical on
// claude-opus-5-6, sonnet-5-6, haiku-5-5, fable-5-2) via the OpenToken
// gateway's /v1/messages usage on 2026-12-23: usage with the image minus usage
// of the same request without it.
func TestClaudePatchImageTokensMatchesMeasurements(t *testing.T) {
	measured := map[Size]int{
		{28, 28}: 4, {56, 56}: 7, {100, 100}: 19, {200, 200}: 67, {500, 500}: 327,
		{1000, 1000}: 1299, {1170, 2532}: 3825, {1568, 1568}: 3139, {2000, 2000}: 4764,
		{2576, 2576}: 4764, {3000, 1000}: 2855, {4000, 3000}: 4743, {8000, 1000}: 1107,
		{1000, 8000}: 1107,
	}
	for size, want := range measured {
		s := size
		if got := ClaudePatchImageTokens(&s); got != want {
			t.Errorf("%dx%d: got %d, measured %d", size.W, size.H, got, want)
		}
	}
}

func TestClaudeImageProfileByModel(t *testing.T) {
	s := testSettings()
	for model, want := range map[string]bool{
		"claude-opus-5-5": true, "claude-sonnet-5-6": true, "claude-haiku-5-5": true, "claude-fable-5-2": true, "": true,
		"claude-sonnet-4-5": false, "claude-opus-4": false, "claude-opus-4-1": false, "claude-3-5-sonnet-20241022": false,
	} {
		if got := claudeUsesPatchImages(model, s); got != want {
			t.Errorf("%q: got %v want %v", model, got, want)
		}
	}
	t.Setenv("CLAUDE_IMAGE_PROFILE", "legacy")
	s = testSettings()
	if claudeUsesPatchImages("claude-opus-5-5", s) {
		t.Error("CLAUDE_IMAGE_PROFILE=legacy ignored")
	}
}

// End to end: the 1170x2532 phone screenshot from the issue (real usage 3837
// on claude-opus-5-5 with a short text part).
func TestClaudeOpus55LargeImage(t *testing.T) {
	body := `{"model":"claude-opus-5-5","messages":[{"role":"user","content":[
		{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + pngB64(1170, 2532) + `"}},
		{"type":"text","text":"描述一下"}]}]}`
	res := mustEstimate(t, body, Options{})
	if res.Breakdown.Image != 3825 {
		t.Fatalf("image=%d want 3825 (%+v)", res.Breakdown.Image, res.Breakdown)
	}
	if d := res.InputTokens - 3837; d < -5 || d > 5 {
		t.Fatalf("total %d, real 3837", res.InputTokens)
	}
}
