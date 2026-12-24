package estimator

import (
	"context"
	"net/http"
	"strings"
)

// Breakdown splits input tokens by content type.
type Breakdown struct {
	Text     int `json:"text"`
	Image    int `json:"image"`
	Video    int `json:"video"`
	Audio    int `json:"audio"`
	Tools    int `json:"tools"`
	Overhead int `json:"overhead"`
}

// Total is the sum of every part.
func (b Breakdown) Total() int {
	return b.Text + b.Image + b.Video + b.Audio + b.Tools + b.Overhead
}

// Result is the API response for one estimate.
type Result struct {
	Provider        string    `json:"provider"`
	Model           any       `json:"model"`
	InputTokens     int       `json:"input_tokens"`
	Breakdown       Breakdown `json:"breakdown"`
	MaxOutputTokens *int64    `json:"max_output_tokens"`
	Method          string    `json:"method"`
	// Present only when the official API was used.
	LocalEstimate *int `json:"local_estimate,omitempty"`
	// Present only when part of the request could not be counted exactly.
	Warnings []string `json:"warnings,omitempty"`
}

const (
	MethodLocal    = "local_estimate"
	MethodOfficial = "official_api"
)

type cachedSize struct {
	size Size
	ok   bool
}

// Context is per-request state shared by the provider estimators.
type Context struct {
	Settings      Settings
	HTTP          *http.Client
	VideoDuration *float64 // ?video_duration=, else the body's top-level video_duration
	Warnings      []string

	ctx        context.Context
	imageCache map[string]cachedSize
}

// Warn records a message once.
func (c *Context) Warn(msg string) {
	for _, w := range c.Warnings {
		if w == msg {
			return
		}
	}
	c.Warnings = append(c.Warnings, msg)
}

// videoPartTypes are content-part types that carry video. OpenAI and Claude
// do not accept video input, so these parts are reported, not counted.
var videoPartTypes = map[string]bool{"video_url": true, "input_video": true, "video": true}

func isVideoPart(part *Object) bool {
	return videoPartTypes[str(part.Get("type"))] || part.Has("video_url")
}

func warnUnsupportedVideo(c *Context, platform string) {
	c.Warn(platform + " does not support video input; video content was not counted.")
}

type localEstimate struct {
	model     any // whatever the body carried (string, nil, ...)
	breakdown Breakdown
	maxOutput *int64
}

func toLower(s string) string         { return strings.ToLower(s) }
func hasPrefix(s, prefix string) bool { return strings.HasPrefix(s, prefix) }
func hasAnyPrefix(s string, ps ...string) bool {
	for _, p := range ps {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}
