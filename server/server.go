// Package server exposes the estimator over HTTP.
package server

import (
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"

	"token-estimator/estimator"
)

// Version is the service version reported by /health.
const Version = "0.2.0"

// New returns the HTTP handler. client is used for image downloads and the
// official counting APIs; nil uses a default client.
func New(client *http.Client) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			methodNotAllowed(w, "GET")
			return
		}
		s := estimator.LoadSettings()
		writeJSON(w, http.StatusOK, map[string]any{
			"status":  "ok",
			"version": Version,
			"official_api": map[string]bool{
				"claude": s.AnthropicAPIKey != "",
				"gemini": s.GeminiAPIKey != "",
			},
		})
	})
	mux.HandleFunc("/v1/tokens/estimate", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			methodNotAllowed(w, "POST")
			return
		}
		handleEstimate(w, r, client)
	})
	registerChat(mux, nil)
	return mux
}

func handleEstimate(w http.ResponseWriter, r *http.Request, client *http.Client) {
	settings := estimator.LoadSettings()
	q := r.URL.Query()

	opts := estimator.Options{
		Provider:    q.Get("provider"),
		UseOfficial: true,
		Settings:    &settings,
		HTTPClient:  client,
	}
	if q.Has("provider") && strings.TrimSpace(opts.Provider) == "" {
		writeError(w, http.StatusBadRequest, "Unknown provider ''. Use openai, claude or gemini.")
		return
	}
	if raw := q.Get("video_duration"); raw != "" {
		d, err := strconv.ParseFloat(raw, 64)
		if err != nil || d < 0 || math.IsNaN(d) || math.IsInf(d, 0) {
			writeError(w, http.StatusUnprocessableEntity, "video_duration must be a number >= 0")
			return
		}
		opts.VideoDuration = &d
	}
	if raw := q.Get("official"); raw != "" {
		b, ok := parseBool(raw)
		if !ok {
			writeError(w, http.StatusUnprocessableEntity, "official must be a boolean")
			return
		}
		opts.UseOfficial = b
	}

	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, settings.MaxBodyBytes))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			writeError(w, http.StatusRequestEntityTooLarge, "Request body too large")
			return
		}
		writeError(w, http.StatusBadRequest, "Could not read request body")
		return
	}

	res, err := estimator.EstimateJSON(r.Context(), data, opts)
	if err != nil {
		var unknown *estimator.ErrUnknownProvider
		var notObj estimator.ErrNotObject
		var unrecognized estimator.ErrUnrecognizedFormat
		var invalid *estimator.ErrInvalidField
		switch {
		case errors.As(err, &unknown), errors.As(err, &unrecognized):
			writeError(w, http.StatusBadRequest, err.Error())
		case errors.As(err, &invalid):
			writeError(w, http.StatusUnprocessableEntity, err.Error())
		case errors.As(err, &notObj):
			writeError(w, http.StatusUnprocessableEntity, err.Error())
		default:
			writeError(w, http.StatusUnprocessableEntity, "Invalid JSON body: "+err.Error())
		}
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func parseBool(s string) (bool, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "1", "true", "t", "yes", "y", "on":
		return true, true
	case "0", "false", "f", "no", "n", "off":
		return false, true
	}
	return false, false
}

func methodNotAllowed(w http.ResponseWriter, allow string) {
	w.Header().Set("Allow", allow)
	writeError(w, http.StatusMethodNotAllowed, "Method Not Allowed")
}

func writeError(w http.ResponseWriter, status int, detail string) {
	writeJSON(w, status, map[string]string{"detail": detail})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}
