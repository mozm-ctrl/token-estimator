package estimator

import (
	"math"
	"unicode"

	"token-estimator/tokenizer"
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

// CharClasses counts the character classes used by the per-class estimate.
// Classes are exclusive and checked in this order: CJK, newline, other
// whitespace, letter, digit, everything else (punctuation and symbols).
// Words counts runs of consecutive (non-CJK) letters.
type CharClasses struct {
	CJK, Letters, Words, Digits, Symbols, Spaces, Newlines int
}

// CountCharClasses classifies every rune of text.
// scripts/calibrate.py mirrors this; keep the two in sync.
func CountCharClasses(text string) CharClasses {
	var c CharClasses
	inWord := false
	for _, r := range text {
		letter := false
		switch {
		case isCJK(r):
			c.CJK++
		case r == '\n' || r == '\r':
			c.Newlines++
		case unicode.IsSpace(r):
			c.Spaces++
		case unicode.IsLetter(r):
			c.Letters++
			letter = true
			if !inWord {
				c.Words++
			}
		case unicode.IsDigit(r):
			c.Digits++
		default:
			c.Symbols++
		}
		inWord = letter
	}
	return c
}

// ApproxTextTokens estimates tokens from character classes. With
// c.Classes set it uses the per-class model; otherwise the two-coefficient
// formula ceil(cjk*CJKTokensPerChar + other/OtherCharsPerToken).
func ApproxTextTokens(text string, c TextCoefficients) int {
	if text == "" {
		return 0
	}
	if k := c.Classes; k != nil {
		n := CountCharClasses(text)
		t := float64(n.CJK)*c.CJKTokensPerChar +
			float64(n.Words)*k.WordTokensPerWord +
			float64(n.Letters)*k.LetterTokensPerChar +
			float64(n.Digits)*k.DigitTokensPerChar +
			float64(n.Symbols)*k.SymbolTokensPerChar +
			float64(n.Spaces)*k.SpaceTokensPerChar +
			float64(n.Newlines)*k.NewlineTokensPerChar
		return int(math.Ceil(t))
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
// tiktoken (OpenAI). Uses the compact tokenizer package: vocabularies are
// embedded in the binary (works offline, gzip-compressed) and each one is
// decompressed the first time an OpenAI request needs it. The server does not
// warm up, so Claude / Gemini-only deployments never pay for them.
// --------------------------------------------------------------------------- //

// WarmUp loads both tokenizer vocabularies now instead of on first use.
func WarmUp() {
	tokenizer.MustGet("o200k_base")
	tokenizer.MustGet("cl100k_base")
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
	return tokenizer.MustGet(EncodingNameFor(model)).Count(text)
}
