package estimator

import (
	"context"
	"fmt"
	"net/http"
)

// Options configures one estimate.
type Options struct {
	Provider      string   // "" = auto-detect
	VideoDuration *float64 // seconds; used when the request has no video metadata
	UseOfficial   bool     // call Anthropic / Gemini counting APIs when keys are set
	Settings      *Settings
	HTTPClient    *http.Client
}

// ErrUnknownProvider is returned for an unrecognised Options.Provider.
type ErrUnknownProvider struct{ Name string }

func (e *ErrUnknownProvider) Error() string {
	return fmt.Sprintf("Unknown provider '%s'. Use openai, claude or gemini.", e.Name)
}

// ErrNotObject is returned when the request body is not a JSON object.
type ErrNotObject struct{}

func (ErrNotObject) Error() string { return "Request body must be a JSON object." }

// ErrUnrecognizedFormat is returned when the body has none of the fields that
// carry a request's input (OpenAI / Claude `messages`, Claude `system`, Gemini
// `contents` / `systemInstruction`), so there is nothing to count.
type ErrUnrecognizedFormat struct{}

func (ErrUnrecognizedFormat) Error() string {
	return "Unrecognized request format: expected an OpenAI or Claude body with a `messages` array, " +
		"or a Gemini body with `contents`. Nothing to count."
}

// ErrInvalidField is returned for a body field with an unusable value.
type ErrInvalidField struct{ Field, Reason string }

func (e *ErrInvalidField) Error() string { return e.Field + " " + e.Reason }

var defaultHTTPClient = &http.Client{}

// Estimate runs: detect provider -> local estimate -> (optional) official API.
func Estimate(ctx context.Context, body *Object, opts Options) (*Result, error) {
	if body == nil {
		return nil, ErrNotObject{}
	}
	settings := LoadSettings()
	if opts.Settings != nil {
		settings = *opts.Settings
	}
	client := opts.HTTPClient
	if client == nil {
		client = defaultHTTPClient
	}
	if ctx == nil {
		ctx = context.Background()
	}
	c := &Context{
		Settings:      settings,
		HTTP:          client,
		VideoDuration: opts.VideoDuration,
		ctx:           ctx,
		imageCache:    map[string]cachedSize{},
	}

	provider := ""
	if opts.Provider != "" {
		provider = NormalizeProvider(opts.Provider)
		if provider == "" {
			return nil, &ErrUnknownProvider{opts.Provider}
		}
	} else {
		provider = DetectProvider(body)
	}
	// Detect format first, then count: a body without messages / contents has
	// nothing a provider would bill, so report it instead of returning 0.
	if !HasKnownFormat(body) {
		return nil, ErrUnrecognizedFormat{}
	}

	var local localEstimate
	switch provider {
	case "openai":
		local = estimateOpenAI(body, c)
	case "claude":
		local = estimateClaude(body, c)
	case "gemini":
		if err := c.loadBodyVideoDuration(body); err != nil {
			return nil, err
		}
		local = estimateGemini(body, c)
	}

	res := &Result{
		Provider:        provider,
		Model:           local.model,
		InputTokens:     local.breakdown.Total(),
		Breakdown:       local.breakdown,
		MaxOutputTokens: local.maxOutput,
		Method:          MethodLocal,
	}
	if opts.UseOfficial && (provider == "claude" || provider == "gemini") {
		if n, ok := tryOfficial(provider, body, c); ok {
			localTotal := res.InputTokens
			res.Method = MethodOfficial
			res.LocalEstimate = &localTotal
			res.InputTokens = n
		}
	}
	if len(c.Warnings) > 0 {
		res.Warnings = c.Warnings
	}
	return res, nil
}

// EstimateJSON parses raw JSON and runs Estimate.
func EstimateJSON(ctx context.Context, data []byte, opts Options) (*Result, error) {
	v, err := ParseJSON(data)
	if err != nil {
		return nil, err
	}
	body, ok := asObject(v)
	if !ok {
		return nil, ErrNotObject{}
	}
	return Estimate(ctx, body, opts)
}
