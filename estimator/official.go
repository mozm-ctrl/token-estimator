package estimator

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Fields accepted by Anthropic's /v1/messages/count_tokens.
var anthropicFields = []string{"model", "messages", "system", "tools", "tool_choice", "thinking", "mcp_servers"}

// Fields accepted by Gemini's countTokens inside generateContentRequest.
var geminiFields = []string{
	"contents", "systemInstruction", "system_instruction", "tools", "toolConfig", "tool_config",
	"cachedContent", "generationConfig", "generation_config",
}

type officialAPIError struct{ msg string }

func (e *officialAPIError) Error() string { return e.msg }

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n])
	}
	return s
}

func (c *Context) postJSON(url string, payload any, headers map[string]string) (int, []byte, error) {
	data, err := json.Marshal(payload)
	if err != nil {
		return 0, nil, err
	}
	ctx := c.ctx
	if d := seconds(c.Settings.OfficialAPITimeout); d > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, d)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(data))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, body, err
}

// anthropicCountTokens calls POST /v1/messages/count_tokens.
func anthropicCountTokens(body *Object, c *Context) (int, error) {
	s := c.Settings
	payload := NewObject()
	for _, k := range anthropicFields {
		if body.Has(k) {
			payload.Set(k, body.Get(k))
		}
	}
	if !payload.Has("model") {
		payload.Set("model", s.DefaultClaudeModel)
	}
	status, data, err := c.postJSON(
		strings.TrimRight(s.AnthropicBaseURL, "/")+"/v1/messages/count_tokens",
		payload,
		map[string]string{"x-api-key": s.AnthropicAPIKey, "anthropic-version": s.AnthropicVersion},
	)
	if err != nil {
		return 0, err
	}
	if status >= 400 {
		return 0, &officialAPIError{fmt.Sprintf("Anthropic count_tokens HTTP %d: %s", status, truncate(string(data), 200))}
	}
	var out struct {
		InputTokens *json.Number `json:"input_tokens"`
	}
	if err := json.Unmarshal(data, &out); err != nil {
		return 0, err
	}
	if n, ok := numberInt(out.InputTokens); ok {
		return n, nil
	}
	return 0, &officialAPIError{"Anthropic count_tokens returned no input_tokens"}
}

// geminiCountTokens calls models/{model}:countTokens.
func geminiCountTokens(body *Object, c *Context) (int, error) {
	s := c.Settings
	model := str(body.Get("model"))
	if model == "" {
		model = s.DefaultGeminiModel
	}
	modelPath := model
	if !strings.HasPrefix(model, "models/") {
		modelPath = "models/" + model
	}
	request := NewObject()
	for _, k := range geminiFields {
		if body.Has(k) {
			request.Set(k, body.Get(k))
		}
	}
	request.Set("model", modelPath)
	payload := NewObject()
	payload.Set("generateContentRequest", request)

	status, data, err := c.postJSON(
		strings.TrimRight(s.GeminiBaseURL, "/")+"/v1beta/"+modelPath+":countTokens",
		payload,
		map[string]string{"x-goog-api-key": s.GeminiAPIKey},
	)
	if err != nil {
		return 0, err
	}
	if status >= 400 {
		return 0, &officialAPIError{fmt.Sprintf("Gemini countTokens HTTP %d: %s", status, truncate(string(data), 200))}
	}
	var out struct {
		TotalTokens *json.Number `json:"totalTokens"`
	}
	if err := json.Unmarshal(data, &out); err != nil {
		return 0, err
	}
	if n, ok := numberInt(out.TotalTokens); ok {
		return n, nil
	}
	return 0, &officialAPIError{"Gemini countTokens returned no totalTokens"}
}

func numberInt(n *json.Number) (int, bool) {
	if n == nil {
		return 0, false
	}
	v, ok := asInt(*n)
	return int(v), ok
}

// tryOfficial returns the official count, or ok=false when not configured or
// failed (in which case a warning is recorded).
func tryOfficial(provider string, body *Object, c *Context) (int, bool) {
	s := c.Settings
	var (
		n   int
		err error
	)
	switch {
	case provider == "claude" && s.AnthropicAPIKey != "":
		n, err = anthropicCountTokens(body, c)
	case provider == "gemini" && s.GeminiAPIKey != "":
		n, err = geminiCountTokens(body, c)
	default:
		return 0, false
	}
	if err != nil {
		var oe *officialAPIError
		msg := err.Error()
		if !errors.As(err, &oe) {
			msg = errKind(err) + ": " + truncate(msg, 200)
		}
		c.Warn("Official API failed, fell back to local estimate: " + msg)
		return 0, false
	}
	return n, true
}
