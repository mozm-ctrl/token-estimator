package estimator

import "strings"

// geminiMediaProfile describes how one family of Gemini models bills media.
// Measured on 2026-12-23 through an OpenAI-compatible gateway
// (/v1/chat/completions usage.prompt_tokens) with one real 11.3 s 1280x720
// H.264/AAC clip, trims of it (2-11 s), re-encodes (224p-720p, 82 KB-2.6 MB),
// a video-only copy, AAC-only audio and PNG images.
//
// Two different rules showed up:
//
//   - "bytes" (gemini-3.6-flash, gemini-3.8-flash, gemini-4-*, gemini-helium):
//     video costs ceil(file bytes / 360), at least 258; duration and
//     resolution do not matter on their own. Audio costs ceil(bytes / 421).
//     Every image costs a flat 1120, whatever its size.
//   - "duration" (gemini-3-flash-preview, gemini-3.1-flash-lite,
//     gemini-3.1-pro): about 64.2 tokens per second of video track plus 24.3
//     per second of its audio track, independent of resolution and bitrate.
//     Audio-only parts cost about 25 tokens per second. Every image costs a
//     flat 1065.
//
// Models matching neither (Gemini 2.x and unknown names) keep the published
// rules: 258-token image tiles and GEMINI_VIDEO_TOKENS_PER_SECOND (263/s).
type geminiMediaProfile struct {
	Name                      string
	ImageTokens               int     // flat per image; 0 = 258-token tiles
	VideoBytesPerToken        float64 // > 0: bill inline video by size
	VideoMinTokens            float64
	VideoTokensPerSecond      float64 // > 0: per-second rate for the video track
	VideoAudioTokensPerSecond float64 // per second of the video's audio track
	AudioBytesPerToken        float64 // > 0: bill inline audio by size
	AudioTokensPerSecond      float64 // > 0: overrides GEMINI_AUDIO_TOKENS_PER_SECOND
}

var (
	geminiBytesPrefixes    = []string{"gemini-3.6", "gemini-3.8", "gemini-4", "gemini-helium"}
	geminiDurationPrefixes = []string{"gemini-3-", "gemini-3.0", "gemini-3.1", "gemini-3.5"}
)

// geminiMediaProfileFor picks the profile from the model name. GEMINI_MEDIA_PROFILE
// (bytes | duration | legacy) forces one for every model.
func geminiMediaProfileFor(model string, s Settings) geminiMediaProfile {
	m := strings.TrimPrefix(strings.ToLower(model), "models/")
	name := strings.ToLower(s.GeminiMediaProfile)
	if name == "" {
		switch {
		case hasAnyPrefix(m, geminiBytesPrefixes...):
			name = "bytes"
		case hasAnyPrefix(m, geminiDurationPrefixes...):
			name = "duration"
		default:
			name = "legacy"
		}
	}
	switch name {
	case "bytes":
		return geminiMediaProfile{
			Name:               "bytes",
			ImageTokens:        s.GeminiBytesImageTokens,
			VideoBytesPerToken: s.GeminiVideoBytesPerToken,
			VideoMinTokens:     258,
			AudioBytesPerToken: s.GeminiAudioBytesPerToken,
		}
	case "duration":
		return geminiMediaProfile{
			Name:                      "duration",
			ImageTokens:               s.GeminiDurationImageTokens,
			VideoTokensPerSecond:      s.GeminiDurationVideoTokensPerSecond,
			VideoAudioTokensPerSecond: s.GeminiDurationVideoAudioTokensPerSecond,
			AudioTokensPerSecond:      s.GeminiDurationAudioTokensPerSecond,
		}
	}
	return geminiMediaProfile{Name: "legacy"}
}
