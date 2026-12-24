package estimator

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"sort"
	"strings"
)

// Size is an image's (width, height) in pixels.
type Size struct{ W, H int }

// --------------------------------------------------------------------------- //
// Header parsing
// --------------------------------------------------------------------------- //

// ImageSizeFromBytes reads width/height from the file header.
// Supports PNG, JPEG, GIF, WebP and BMP. ok is false when unknown.
func ImageSizeFromBytes(data []byte) (Size, bool) {
	n := len(data)
	if n < 10 {
		return Size{}, false
	}
	// PNG
	if n >= 24 && string(data[:8]) == "\x89PNG\r\n\x1a\n" {
		return Size{int(binary.BigEndian.Uint32(data[16:20])), int(binary.BigEndian.Uint32(data[20:24]))}, true
	}
	// GIF
	if s := string(data[:6]); s == "GIF87a" || s == "GIF89a" {
		return Size{int(binary.LittleEndian.Uint16(data[6:8])), int(binary.LittleEndian.Uint16(data[8:10]))}, true
	}
	// BMP
	if n >= 26 && string(data[:2]) == "BM" {
		w := int32(binary.LittleEndian.Uint32(data[18:22]))
		h := int32(binary.LittleEndian.Uint32(data[22:26]))
		return Size{absInt(int(w)), absInt(int(h))}, true
	}
	// WebP
	if n >= 30 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP" {
		switch string(data[12:16]) {
		case "VP8 ":
			w := binary.LittleEndian.Uint16(data[26:28])
			h := binary.LittleEndian.Uint16(data[28:30])
			return Size{int(w & 0x3FFF), int(h & 0x3FFF)}, true
		case "VP8L":
			b := data[21:25]
			w := 1 + ((int(b[1]&0x3F) << 8) | int(b[0]))
			h := 1 + ((int(b[3]&0x0F) << 10) | (int(b[2]) << 2) | (int(b[1]&0xC0) >> 6))
			return Size{w, h}, true
		case "VP8X":
			w := 1 + int(uint32(data[24])|uint32(data[25])<<8|uint32(data[26])<<16)
			h := 1 + int(uint32(data[27])|uint32(data[28])<<8|uint32(data[29])<<16)
			return Size{w, h}, true
		}
		return Size{}, false
	}
	// JPEG
	if data[0] == 0xFF && data[1] == 0xD8 {
		return jpegSize(data)
	}
	return Size{}, false
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func isJPEGSOF(m byte) bool {
	switch m {
	case 0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF:
		return true
	}
	return false
}

func jpegSize(data []byte) (Size, bool) {
	i, n := 2, len(data)
	for i < n {
		for i < n && data[i] != 0xFF {
			i++
		}
		for i < n && data[i] == 0xFF {
			i++
		}
		if i >= n {
			return Size{}, false
		}
		marker := data[i]
		i++
		if marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7) {
			continue // markers without a length field
		}
		if marker == 0xD9 || i+2 > n {
			return Size{}, false
		}
		segLen := int(binary.BigEndian.Uint16(data[i : i+2]))
		if isJPEGSOF(marker) {
			if i+7 > n {
				return Size{}, false
			}
			h := int(binary.BigEndian.Uint16(data[i+3 : i+5]))
			w := int(binary.BigEndian.Uint16(data[i+5 : i+7]))
			return Size{w, h}, true
		}
		i += segLen
	}
	return Size{}, false
}

// DecodeBase64 is lenient like Python's base64.b64decode(validate=False):
// whitespace and other non-alphabet characters are ignored, padding is optional,
// and URL-safe input is accepted.
func DecodeBase64(s string) []byte {
	var sb strings.Builder
	sb.Grow(len(s))
	urlSafe := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'A' && c <= 'Z', c >= 'a' && c <= 'z', c >= '0' && c <= '9', c == '+', c == '/':
			sb.WriteByte(c)
		case c == '-':
			sb.WriteByte('+')
			urlSafe = true
		case c == '_':
			sb.WriteByte('/')
			urlSafe = true
		}
	}
	_ = urlSafe
	clean := sb.String()
	if len(clean)%4 == 1 { // an impossible trailing char; drop it
		clean = clean[:len(clean)-1]
	}
	if clean == "" {
		return nil
	}
	out, err := base64.RawStdEncoding.DecodeString(clean)
	if err != nil {
		return nil
	}
	return out
}

// SizeFromBase64 decodes base64 image data and reads its header.
func SizeFromBase64(data string) (Size, bool) {
	raw := DecodeBase64(data)
	if raw == nil {
		return Size{}, false
	}
	return ImageSizeFromBytes(raw)
}

var dataURLRe = regexp.MustCompile(`(?s)^data:([\w.+-]+/[\w.+-]+)?(?:;[^,]*)?;base64,(.*)$`)

// ParseDataURL splits a base64 data URL into (mime, payload).
func ParseDataURL(url string) (mime, data string, ok bool) {
	m := dataURLRe.FindStringSubmatch(url)
	if m == nil {
		return "", "", false
	}
	return m[1], m[2], true
}

func shortURL(u string) string {
	r := []rune(u)
	if len(r) > 80 {
		return string(r[:80])
	}
	return u
}

// FetchImageSize downloads just enough of an image to read its header,
// bounded by IMAGE_FETCH_TIMEOUT and IMAGE_FETCH_MAX_BYTES.
func (c *Context) FetchImageSize(url string) (Size, bool) {
	if r, ok := c.imageCache[url]; ok {
		return r.size, r.ok
	}
	size, ok := c.fetchImageSize(url)
	c.imageCache[url] = cachedSize{size, ok}
	return size, ok
}

func (c *Context) fetchImageSize(url string) (Size, bool) {
	s := c.Settings
	lower := strings.ToLower(url)
	if !strings.HasPrefix(lower, "http://") && !strings.HasPrefix(lower, "https://") {
		c.Warn("Unsupported image URL scheme, size unknown: " + shortURL(url))
		return Size{}, false
	}
	ctx := c.ctx
	if d := seconds(s.ImageFetchTimeout); d > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, d)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		c.Warn(fmt.Sprintf("Image download failed (%s): %s", errKind(err), shortURL(url)))
		return Size{}, false
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		c.Warn(fmt.Sprintf("Image download failed (%s): %s", errKind(err), shortURL(url)))
		return Size{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		c.Warn(fmt.Sprintf("Image download failed (HTTP %d): %s", resp.StatusCode, shortURL(url)))
		return Size{}, false
	}

	buf := make([]byte, 0, 64*1024)
	chunk := make([]byte, 32*1024)
	for {
		n, rerr := resp.Body.Read(chunk)
		if n > 0 {
			buf = append(buf, chunk[:n]...)
			if size, ok := ImageSizeFromBytes(buf); ok {
				return size, true
			}
			if len(buf) >= s.ImageFetchMaxBytes {
				c.Warn(fmt.Sprintf("Image exceeds size limit (%d bytes): %s", s.ImageFetchMaxBytes, shortURL(url)))
				return Size{}, false
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			c.Warn(fmt.Sprintf("Image download failed (%s): %s", errKind(rerr), shortURL(url)))
			return Size{}, false
		}
	}
	c.Warn("Could not parse image header: " + shortURL(url))
	return Size{}, false
}

func errKind(err error) string {
	msg := err.Error()
	switch {
	case strings.Contains(msg, "deadline exceeded") || strings.Contains(msg, "Timeout"):
		return "timeout"
	case strings.Contains(msg, "no such host"):
		return "dns error"
	case strings.Contains(msg, "connection refused"):
		return "connection refused"
	}
	return "request error"
}

// --------------------------------------------------------------------------- //
// OpenAI
// --------------------------------------------------------------------------- //

// openAIImageCost is either tile-based (Base/Tile) or patch-based (Multiplier).
type openAIImageCost struct {
	Base, Tile int
	Multiplier float64 // > 0 means patch-based
	MaxPatches int
}

// Ordered: first prefix match wins, so more specific names come first.
var openAIImageCosts = []struct {
	prefix string
	cost   openAIImageCost
}{
	{"gpt-4o-mini", openAIImageCost{Base: 2833, Tile: 5667}},
	{"gpt-4.1-nano", openAIImageCost{Multiplier: 2.46, MaxPatches: 1536}},
	{"gpt-4.1-mini", openAIImageCost{Multiplier: 1.62, MaxPatches: 1536}},
	{"gpt-5-nano", openAIImageCost{Multiplier: 2.46, MaxPatches: 1536}},
	{"gpt-5-mini", openAIImageCost{Multiplier: 1.62, MaxPatches: 1536}},
	{"o4-mini", openAIImageCost{Multiplier: 1.72, MaxPatches: 1536}},
	{"gpt-5", openAIImageCost{Base: 70, Tile: 140}},
	{"o1", openAIImageCost{Base: 75, Tile: 150}},
	{"o3", openAIImageCost{Base: 75, Tile: 150}},
	{"computer-use-preview", openAIImageCost{Base: 65, Tile: 129}},
}

var openAIDefaultCost = openAIImageCost{Base: 85, Tile: 170} // gpt-4o, gpt-4.1, gpt-4.5, ...

func openAIImageCostFor(model string) openAIImageCost {
	m := toLower(model)
	for _, e := range openAIImageCosts {
		if hasPrefix(m, e.prefix) {
			return e.cost
		}
	}
	return openAIDefaultCost
}

// OpenAIImageTokens applies OpenAI's vision pricing. size may be nil (assumed 1024x1024).
func OpenAIImageTokens(size *Size, detail, model string) int {
	cost := openAIImageCostFor(model)
	w, h := 1024.0, 1024.0
	if size != nil {
		w, h = float64(size.W), float64(size.H)
	}
	if gpt5HiresRe.MatchString(toLower(model)) && toLower(detail) != "low" {
		return gpt5HiresImageTokens(w, h, detail)
	}
	if cost.Multiplier > 0 {
		return openAIPatchTokens(w, h, cost)
	}
	if detail == "" {
		detail = "auto"
	}
	if toLower(detail) == "low" {
		return cost.Base
	}
	// 1) fit inside 2048 x 2048
	if math.Max(w, h) > 2048 {
		r := 2048.0 / math.Max(w, h)
		w, h = w*r, h*r
	}
	// 2) shortest side -> 768 (downscale only)
	if math.Min(w, h) > 768 {
		r := 768.0 / math.Min(w, h)
		w, h = w*r, h*r
	}
	tiles := int(math.Ceil(w/512.0) * math.Ceil(h/512.0))
	return cost.Base + cost.Tile*tiles
}

func openAIPatchTokens(w, h float64, cost openAIImageCost) int {
	const patch = 32.0
	patches := math.Ceil(w/patch) * math.Ceil(h/patch)
	maxP := float64(cost.MaxPatches)
	if patches > maxP {
		r := math.Sqrt(patch * patch * maxP / (w * h))
		r = r * math.Min(
			math.Floor(w*r/patch)/(w*r/patch),
			math.Floor(h*r/patch)/(h*r/patch),
		)
		rw, rh := w*r, h*r
		patches = math.Min(math.Ceil(rw/patch)*math.Ceil(rh/patch), maxP)
	}
	return int(math.Ceil(patches * cost.Multiplier))
}

// --------------------------------------------------------------------------- //
// Claude
// --------------------------------------------------------------------------- //

const (
	claudeMaxEdge   = 1568
	claudeMaxTokens = 1600
)

// ClaudeImageTokens = ceil(w*h/750) after scaling the long edge to <= 1568,
// capped at ~1600 tokens. size nil -> the cap.
func ClaudeImageTokens(size *Size) int {
	if size == nil {
		return claudeMaxTokens
	}
	w, h := float64(size.W), float64(size.H)
	if w <= 0 || h <= 0 {
		return 0
	}
	scale := 1.0
	if math.Max(w, h) > claudeMaxEdge {
		scale = claudeMaxEdge / math.Max(w, h)
	}
	// Also shrink if the area would still exceed ~1600 tokens.
	areaLimit := claudeMaxTokens * 750.0
	if (w*scale)*(h*scale) > areaLimit {
		scale = math.Min(scale, math.Sqrt(areaLimit/(w*h)))
	}
	sw, sh := math.Trunc(w*scale), math.Trunc(h*scale)
	t := int(math.Ceil(sw * sh / 750.0))
	if t > claudeMaxTokens {
		t = claudeMaxTokens
	}
	return t
}

// --------------------------------------------------------------------------- //
// Gemini
// --------------------------------------------------------------------------- //

const (
	geminiTokensPerTile = 258
	geminiSmallEdge     = 384
	geminiTile          = 768
)

// GeminiImageTokens: <=384x384 costs 258; larger images are cut into 768x768
// tiles of 258 each. size nil -> one tile.
func GeminiImageTokens(size *Size) int {
	if size == nil {
		return geminiTokensPerTile
	}
	if size.W <= geminiSmallEdge && size.H <= geminiSmallEdge {
		return geminiTokensPerTile
	}
	tiles := int(math.Ceil(float64(size.W)/geminiTile) * math.Ceil(float64(size.H)/geminiTile))
	if tiles < 1 {
		tiles = 1
	}
	return geminiTokensPerTile * tiles
}

func sizePtr(s Size, ok bool) *Size {
	if !ok {
		return nil
	}
	return &s
}

// --------------------------------------------------------------------------- //
// Claude 5+ high-resolution images
// --------------------------------------------------------------------------- //

// Measured on 2026-12-23 (OpenToken gateway /v1/messages usage) for
// claude-opus-5-5, claude-opus-5-6, claude-sonnet-5-6, claude-haiku-5-5 and
// claude-fable-5-2, which all bill identically: the image is cut into 28x28
// patches, each costs one token, plus 3 tokens per image. It is first scaled
// so its long edge is <= 2576 px, then shrunk further (largest scale wins) until
// the patch grid fits in 4784 patches (~3.75 MP). Every one of 14 sizes from
// 28x28 to 8000x1000 matched exactly.
const (
	claudePatch           = 28
	claudePatchMaxEdge    = 2576
	claudePatchMaxPatches = 4784
	claudePatchPerImage   = 3
)

// ClaudePatchImageTokens is the Claude 5+ rule. size nil -> the maximum.
func ClaudePatchImageTokens(size *Size) int {
	if size == nil {
		return claudePatchMaxPatches + claudePatchPerImage
	}
	w, h := float64(size.W), float64(size.H)
	if w <= 0 || h <= 0 {
		return 0
	}
	grid := func(s float64) (int, int) {
		// Small epsilon so 28*k/w*w lands on k, not k+1, after float error.
		return int(math.Ceil(w*s/claudePatch - 1e-9)), int(math.Ceil(h*s/claudePatch - 1e-9))
	}
	s0 := math.Min(1, claudePatchMaxEdge/math.Max(w, h))
	if gw, gh := grid(s0); gw*gh <= claudePatchMaxPatches {
		return gw*gh + claudePatchPerImage
	}
	// The patch count only changes where a side crosses a multiple of 28 px;
	// try those scales from largest to smallest and take the first that fits.
	var cands []float64
	for _, side := range []float64{w, h} {
		for k := int(math.Ceil(side * s0 / claudePatch)); k >= 1; k-- {
			if s := claudePatch * float64(k) / side; s <= s0 {
				cands = append(cands, s)
			}
		}
	}
	sort.Sort(sort.Reverse(sort.Float64Slice(cands)))
	for _, s := range cands {
		if gw, gh := grid(s); gw*gh <= claudePatchMaxPatches {
			return max(gw, 1)*max(gh, 1) + claudePatchPerImage
		}
	}
	return 1 + claudePatchPerImage
}

// Claude 3.x / 4.x model names keep the legacy w*h/750 rule.
var claudeLegacyImageRe = regexp.MustCompile(`^claude-(instant|2|3|(opus|sonnet|haiku)-4)([-.@]|$)`)

// claudeUsesPatchImages reports whether a Claude model bills images with the
// Claude 5+ patch rule. CLAUDE_IMAGE_PROFILE=patch|legacy forces one for every model.
func claudeUsesPatchImages(model string, s Settings) bool {
	switch strings.ToLower(s.ClaudeImageProfile) {
	case "patch":
		return true
	case "legacy":
		return false
	}
	return !claudeLegacyImageRe.MatchString(strings.ToLower(strings.TrimSpace(model)))
}

// gpt-5.5 and later (incl. gpt-6) bill images by 32x32 patches at 1.2 tokens
// each. "high" first fits the long edge into 2048 px; "original" and "auto"
// keep the full resolution. Measured 2026-12-23 via the OpenToken gateway on
// gpt-5.6-sol: six sizes from 730x374 to 1170x2532 within 1 token.
var gpt5HiresRe = regexp.MustCompile(`^gpt-(5\.([5-9]|\d\d)|[6-9])`)

const (
	gpt5PatchTokens = 1.2
	gpt5HighMaxEdge = 2048
	gpt5MaxPatches  = 10240 // not measured; large images are scaled to fit
)

func gpt5HiresImageTokens(w, h float64, detail string) int {
	if w <= 0 || h <= 0 {
		return 0
	}
	if toLower(detail) == "high" && math.Max(w, h) > gpt5HighMaxEdge {
		r := gpt5HighMaxEdge / math.Max(w, h)
		w, h = math.Floor(w*r), math.Floor(h*r)
	}
	patches := math.Ceil(w/32) * math.Ceil(h/32)
	if patches > gpt5MaxPatches {
		r := math.Sqrt(gpt5MaxPatches / patches)
		patches = math.Ceil(w*r/32) * math.Ceil(h*r/32)
	}
	return int(math.Ceil(patches*gpt5PatchTokens - 1e-9))
}
