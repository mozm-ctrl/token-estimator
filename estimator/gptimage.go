package estimator

import (
	"math"
	"regexp"
	"strconv"
	"strings"
)

// OpenAI image models (gpt-image-*) through the Images API:
//
//	POST /v1/images/generations  {"model","prompt","size","quality","n"}
//	POST /v1/images/edits        same, plus input "image" (base64 or data URL;
//	                             a list for several images)
//
// Measured on 2026-12-24 via the OpenToken gateway on gpt-image-2,
// gpt-image-2.5-sunburst and gpt-image-2.6-flare (all identical):
//   - input  = prompt text tokens (o200k) + per input image
//     ceil(1.62 x 32px patches) (1024x1024 -> 1659, 512 -> 415, 1536x1024 -> 2489)
//   - output = n x per-megapixel rate of the requested size:
//     low 272, medium 1056, high 4160 (1024x1536 low = 408, 2048x2048 low = 1088).
//     quality "auto" bills like medium; size "auto" like 1024x1024 at low
//     (~414 at low, 1607 at auto/auto). Output is returned as
//     max_output_tokens / output_tokens; only input_tokens count as input.

var gptImageRe = regexp.MustCompile(`^(gpt-image|chatgpt-image|dall-e)`)

func isGPTImageBody(body *Object) bool {
	if _, ok := asList(body.Get("messages")); ok {
		return false
	}
	_, hasPrompt := asString(body.Get("prompt"))
	return hasPrompt && gptImageRe.MatchString(toLower(str(pyOr(body.Get("model"), ""))))
}

var gptImageOutputPerMP = map[string]float64{"low": 272, "medium": 1056, "high": 4160, "auto": 1056, "": 1056}

const (
	gptImageInputPatchTokens = 1.62
	gptImageAutoLowTokens    = 414  // size "auto" at low quality
	gptImageAutoAutoTokens   = 1607 // size and quality both "auto" / omitted
)

func gptImageOutputTokens(size, quality string) int {
	q := toLower(strings.TrimSpace(quality))
	rate, ok := gptImageOutputPerMP[q]
	if !ok {
		rate = gptImageOutputPerMP["medium"]
	}
	s := toLower(strings.TrimSpace(size))
	if s == "" || s == "auto" {
		if q == "low" {
			return gptImageAutoLowTokens
		}
		if q == "" || q == "auto" {
			return gptImageAutoAutoTokens
		}
		return int(math.Round(rate * 1.5)) // auto usually picks a 1.5 MP size
	}
	parts := strings.SplitN(s, "x", 2)
	if len(parts) == 2 {
		w, err1 := strconv.Atoi(parts[0])
		h, err2 := strconv.Atoi(parts[1])
		if err1 == nil && err2 == nil && w > 0 && h > 0 {
			return int(math.Round(rate * float64(w*h) / (1024 * 1024)))
		}
	}
	return int(rate)
}

func gptImageInputImageTokens(size *Size) int {
	if size == nil {
		return int(math.Ceil(1024 * gptImageInputPatchTokens))
	}
	p := math.Ceil(float64(size.W)/32) * math.Ceil(float64(size.H)/32)
	return int(math.Ceil(p*gptImageInputPatchTokens - 1e-9))
}

func estimateGPTImage(body *Object, c *Context) localEstimate {
	model := str(pyOr(body.Get("model"), ""))
	bd := &Breakdown{}
	bd.Text = CountOpenAIText(str(body.Get("prompt")), "gpt-4o")

	var images []any
	switch v := body.Get("image").(type) {
	case string:
		images = []any{v}
	case []any:
		images = v
	}
	for _, im := range images {
		s, _ := asString(im)
		if _, data, ok := ParseDataURL(s); ok {
			s = data
		}
		size := sizePtr(SizeFromBase64(s))
		if size == nil {
			c.Warn("Could not read an input image size; assumed 1024x1024.")
		}
		bd.Image += gptImageInputImageTokens(size)
	}
	n := int64(1)
	if v, ok := asInt(body.Get("n")); ok && v > 0 {
		n = v
	}
	out := n * int64(gptImageOutputTokens(str(body.Get("size")), str(body.Get("quality"))))
	return localEstimate{model: model, breakdown: *bd, maxOutput: &out}
}
