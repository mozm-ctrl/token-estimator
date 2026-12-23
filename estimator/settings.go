package estimator

import (
	"math"
	"os"
	"strconv"
	"strings"
	"time"
)

// TextCoefficients drive the approximate (non-tiktoken) text counter.
//
// Without Classes (Gemini, or Claude with CLAUDE_OTHER_CHARS_PER_TOKEN set):
//
//	tokens ≈ ceil(cjkChars*CJKTokensPerChar + otherChars/OtherCharsPerToken)
//
// With Classes (Claude default), every character class has its own weight:
//
//	tokens ≈ ceil(cjk*CJK + words*Word + letters*Letter + digits*Digit +
//	              symbols*Symbol + spaces*Space + newlines*Newline)
type TextCoefficients struct {
	CJKTokensPerChar   float64
	OtherCharsPerToken float64
	Classes            *ClassCoefficients
}

// ClassCoefficients are the per-class weights (tokens per unit). The defaults
// come from scripts/calibrate.py fitted on estimator/testdata/claude_calibration.json.
type ClassCoefficients struct {
	WordTokensPerWord    float64 // per run of letters (Latin, Cyrillic, ...)
	LetterTokensPerChar  float64 // per letter, on top of the per-word cost
	DigitTokensPerChar   float64
	SymbolTokensPerChar  float64 // punctuation and symbols: {}[]":, etc.
	SpaceTokensPerChar   float64 // spaces, tabs
	NewlineTokensPerChar float64
}

// Settings holds every tunable. LoadSettings reads them from the environment;
// the server calls it per request so changes need no code edits.
type Settings struct {
	// Official token-counting APIs (optional). Empty key = local estimate only.
	AnthropicAPIKey    string
	GeminiAPIKey       string
	AnthropicBaseURL   string
	GeminiBaseURL      string
	AnthropicVersion   string
	OfficialAPITimeout float64 // seconds
	DefaultClaudeModel string
	DefaultGeminiModel string

	// Approximate text counting.
	ClaudeText TextCoefficients
	GeminiText TextCoefficients

	// Per-message structural overhead.
	OpenAITokensPerMessage int
	OpenAIReplyPriming     int
	ClaudeTokensPerMessage int
	ClaudeTokensPerRequest int // fixed framing added once per Claude request
	GeminiTokensPerMessage int
	// Hidden system prompt Anthropic injects when `tools` are present.
	ClaudeToolSystemPromptAuto int
	ClaudeToolSystemPromptAny  int

	// Media.
	GeminiVideoTokensPerSecond float64
	GeminiAudioTokensPerSecond float64
	ImageFetchTimeout          float64 // seconds
	ImageFetchMaxBytes         int

	// HTTP server: maximum request body size (enforced with http.MaxBytesReader).
	MaxBodyBytes int64
}

// LoadSettings reads Settings from environment variables, falling back to defaults.
func LoadSettings() Settings {
	return Settings{
		AnthropicAPIKey:    envStr("ANTHROPIC_API_KEY"),
		GeminiAPIKey:       firstNonEmpty(envStr("GEMINI_API_KEY"), envStr("GOOGLE_API_KEY")),
		AnthropicBaseURL:   firstNonEmpty(envStr("ANTHROPIC_BASE_URL"), "https://api.anthropic.com"),
		GeminiBaseURL:      firstNonEmpty(envStr("GEMINI_BASE_URL"), "https://generativelanguage.googleapis.com"),
		AnthropicVersion:   firstNonEmpty(envStr("ANTHROPIC_VERSION"), "2023-06-01"),
		OfficialAPITimeout: envFloat("OFFICIAL_API_TIMEOUT", 10),
		DefaultClaudeModel: firstNonEmpty(envStr("DEFAULT_CLAUDE_MODEL"), "claude-sonnet-4-5"),
		DefaultGeminiModel: firstNonEmpty(envStr("DEFAULT_GEMINI_MODEL"), "gemini-2.5-flash"),
		ClaudeText:         claudeTextCoefficients(),
		GeminiText: TextCoefficients{
			CJKTokensPerChar:   envFloat("GEMINI_CJK_TOKENS_PER_CHAR", 1.0),
			OtherCharsPerToken: envFloat("GEMINI_OTHER_CHARS_PER_TOKEN", 4.0),
		},
		OpenAITokensPerMessage:     envInt("OPENAI_TOKENS_PER_MESSAGE", 3),
		OpenAIReplyPriming:         envInt("OPENAI_REPLY_PRIMING", 3),
		ClaudeTokensPerMessage:     envInt("CLAUDE_TOKENS_PER_MESSAGE", 2),
		ClaudeTokensPerRequest:     envInt("CLAUDE_TOKENS_PER_REQUEST", 6),
		GeminiTokensPerMessage:     envInt("GEMINI_TOKENS_PER_MESSAGE", 0),
		ClaudeToolSystemPromptAuto: envInt("CLAUDE_TOOL_SYSTEM_PROMPT_AUTO", 346),
		ClaudeToolSystemPromptAny:  envInt("CLAUDE_TOOL_SYSTEM_PROMPT_ANY", 313),
		GeminiVideoTokensPerSecond: envFloat("GEMINI_VIDEO_TOKENS_PER_SECOND", 263),
		GeminiAudioTokensPerSecond: envFloat("GEMINI_AUDIO_TOKENS_PER_SECOND", 32),
		ImageFetchTimeout:          envFloat("IMAGE_FETCH_TIMEOUT", 5),
		ImageFetchMaxBytes:         envInt("IMAGE_FETCH_MAX_BYTES", 10*1024*1024),
		MaxBodyBytes:               maxBodyBytes(),
	}
}

const defaultMaxBodyBytes = 20 * 1024 * 1024

// maxBodyBytes reads MAX_BODY_BYTES; missing, invalid or non-positive values
// use the 20 MB default.
func maxBodyBytes() int64 {
	if n := envInt("MAX_BODY_BYTES", defaultMaxBodyBytes); n > 0 {
		return int64(n)
	}
	return defaultMaxBodyBytes
}

// claudeTextCoefficients returns the calibrated per-class model. Setting
// CLAUDE_OTHER_CHARS_PER_TOKEN switches Claude back to the two-coefficient
// formula (CJK + other chars), for anyone who tuned the old model.
func claudeTextCoefficients() TextCoefficients {
	c := TextCoefficients{CJKTokensPerChar: envFloat("CLAUDE_CJK_TOKENS_PER_CHAR", 1.1303)}
	if envStr("CLAUDE_OTHER_CHARS_PER_TOKEN") != "" {
		c.OtherCharsPerToken = envFloat("CLAUDE_OTHER_CHARS_PER_TOKEN", 4.0)
		return c
	}
	c.Classes = &ClassCoefficients{
		WordTokensPerWord:    envFloat("CLAUDE_WORD_TOKENS_PER_WORD", 0.6221),
		LetterTokensPerChar:  envFloat("CLAUDE_LETTER_TOKENS_PER_CHAR", 0.1959),
		DigitTokensPerChar:   envFloat("CLAUDE_DIGIT_TOKENS_PER_CHAR", 0.7731),
		SymbolTokensPerChar:  envFloat("CLAUDE_SYMBOL_TOKENS_PER_CHAR", 0.6742),
		SpaceTokensPerChar:   envFloat("CLAUDE_SPACE_TOKENS_PER_CHAR", 0.1409),
		NewlineTokensPerChar: envFloat("CLAUDE_NEWLINE_TOKENS_PER_CHAR", 2.2288),
	}
	return c
}

func envStr(name string) string { return strings.TrimSpace(os.Getenv(name)) }

func envFloat(name string, def float64) float64 {
	raw := envStr(name)
	if raw == "" {
		return def
	}
	f, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return def
	}
	return f
}

func envInt(name string, def int) int {
	f := envFloat(name, float64(def))
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return def
	}
	return int(f) // truncates toward zero
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func seconds(f float64) time.Duration {
	if f <= 0 || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0
	}
	return time.Duration(f * float64(time.Second))
}
