package estimator

import (
	"math"
	"sync"

	tiktoken "github.com/pkoukk/tiktoken-go"
	tiktokenloader "github.com/pkoukk/tiktoken-go-loader"
)

// --------------------------------------------------------------------------- //
// Approximate counting (Claude / Gemini without an API key).
// --------------------------------------------------------------------------- //

// Code point ranges treated as "CJK-like" (roughly one token per character).
var cjkRanges = [][2]rune{
	{0x1100, 0x11FF},   // Hangul Jamo
	{0x2E80, 0x2FDF},   // CJK radicals
	{0x3000, 0x303F},   // CJK symbols and punctuation
	{0x3040, 0x30FF},   // Hiragana, Katakana
	{0x3100, 0x31FF},   // Bopomofo, Hangul compat, Katakana ext
	{0x3400, 0x4DBF},   // CJK Ext A
	{0x4E00, 0x9FFF},   // CJK Unified Ideographs
	{0xAC00, 0xD7AF},   // Hangul syllables
	{0xF900, 0xFAFF},   // CJK compatibility ideographs
	{0xFF00, 0xFFEF},   // Full-width forms
	{0x20000, 0x2FA1F}, // CJK Ext B-F, compat supplement
}

func isCJK(r rune) bool {
	for _, rg := range cjkRanges {
		if r >= rg[0] && r <= rg[1] {
			return true
		}
	}
	return false
}

// ApproxTextTokens estimates tokens from character classes.
func ApproxTextTokens(text string, c TextCoefficients) int {
	if text == "" {
		return 0
	}
	cjk, total := 0, 0
	for _, r := range text {
		total++
		if isCJK(r) {
			cjk++
		}
	}
	other := total - cjk
	per := c.OtherCharsPerToken
	if !(per > 0) {
		per = 4.0
	}
	return int(math.Ceil(float64(cjk)*c.CJKTokensPerChar + float64(other)/per))
}

// --------------------------------------------------------------------------- //
// tiktoken (OpenAI). Vocabularies are embedded in the binary, so counting
// works offline. Encoders are built once and shared (they are read-only).
// --------------------------------------------------------------------------- //

func init() {
	tiktoken.SetBpeLoader(tiktokenloader.NewOfflineLoader())
}

var (
	encMu sync.Mutex
	encs  = map[string]*tiktoken.Tiktoken{}
)

func encoding(name string) *tiktoken.Tiktoken {
	encMu.Lock()
	defer encMu.Unlock()
	if e, ok := encs[name]; ok {
		return e
	}
	e, err := tiktoken.GetEncoding(name)
	if err != nil {
		// Vocabularies are embedded; failure here is a build problem.
		panic("tiktoken: cannot load " + name + ": " + err.Error())
	}
	encs[name] = e
	return e
}

// WarmUp loads the tiktoken vocabularies ahead of the first request.
func WarmUp() {
	encoding("o200k_base")
	encoding("cl100k_base")
}

var o200kPrefixes = []string{
	"gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "chatgpt-4o", "o1", "o3", "o4", "gpt-oss",
}

// EncodingNameFor picks the tiktoken vocabulary for an OpenAI model name.
func EncodingNameFor(model string) string {
	m := toLower(model)
	for _, p := range o200kPrefixes {
		if hasPrefix(m, p) {
			return "o200k_base"
		}
	}
	return "cl100k_base"
}

// CountOpenAIText counts tokens exactly as tiktoken does
// (special-token text is encoded as ordinary text).
func CountOpenAIText(text, model string) int {
	if text == "" {
		return 0
	}
	return len(encoding(EncodingNameFor(model)).EncodeOrdinary(text))
}
