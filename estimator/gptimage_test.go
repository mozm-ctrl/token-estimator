package estimator

import (
	"encoding/base64"
	"testing"
)

// Real gateway usage (OpenToken /v1/images/*, gpt-image-2, 2026-12-24).
func TestGPTImageGenerations(t *testing.T) {
	cases := []struct {
		body    string
		in, out int
	}{
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1024","quality":"low"}`, 2, 272},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1536","quality":"low"}`, 2, 408},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1536x1024","quality":"medium"}`, 2, 1584},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1024","quality":"high"}`, 2, 4160},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1536","quality":"high"}`, 2, 6240},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"2048x2048","quality":"low"}`, 2, 1088},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1024","quality":"low","n":2}`, 2, 544},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"1024x1024","quality":"auto"}`, 2, 1056},
		{`{"model":"gpt-image-2","prompt":"a cat","size":"auto","quality":"low"}`, 2, 414},
		{`{"model":"gpt-image-2","prompt":"a cat"}`, 2, 1607},
		{`{"model":"gpt-image-2.6-flare","prompt":"一只橘猫躺在绿色天鹅绒沙发上，午后阳光从窗户照进来，背景有书架和绿植，写实风格。","size":"1024x1024","quality":"low"}`, 41, 272},
	}
	for _, c := range cases {
		res := mustEstimate(t, c.body, Options{})
		if res.Provider != "openai" || res.InputTokens != c.in || res.MaxOutputTokens == nil || int(*res.MaxOutputTokens) != c.out {
			t.Errorf("%s: input %d (want %d), output %v (want %d)", c.body, res.InputTokens, c.in, res.MaxOutputTokens, c.out)
		}
	}
}

func TestGPTImageEdits(t *testing.T) {
	img := func(w, h int) string { return base64.StdEncoding.EncodeToString(pngBytes(w, h)) }
	for _, c := range []struct {
		body string
		in   int
	}{
		{`{"model":"gpt-image-2","prompt":"a cat","image":"` + img(1024, 1024) + `","size":"1024x1024","quality":"low"}`, 1661},
		{`{"model":"gpt-image-2","prompt":"a cat","image":"data:image/png;base64,` + img(512, 512) + `"}`, 417},
		{`{"model":"gpt-image-2","prompt":"a cat","image":["` + img(1536, 1024) + `"]}`, 2491},
		{`{"model":"gpt-image-2","prompt":"a cat","image":["` + img(1024, 1024) + `","` + img(512, 512) + `"]}`, 2076},
	} {
		if got := mustEstimate(t, c.body, Options{}).InputTokens; got != c.in {
			t.Errorf("edit input %d, want %d", got, c.in)
		}
	}
}
