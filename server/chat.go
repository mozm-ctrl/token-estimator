package server

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"token-estimator/estimator"
)

// The /chat page is a small chat box that shows the estimated input tokens of
// the message being typed (plus the whole conversation so far) before it is
// sent. Nothing reaches a model until "Send" is pressed; then /chat/send
// forwards that exact request to the gateway (GATEWAY_URL / GATEWAY_KEY) and
// returns the reply with the real usage.

//go:embed chat.html
var chatHTML []byte

func registerChat(mux *http.ServeMux, client *http.Client) {
	mux.HandleFunc("/chat", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			methodNotAllowed(w, "GET")
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(chatHTML)
	})
	mux.HandleFunc("/chat/config", func(w http.ResponseWriter, r *http.Request) {
		gw, key := gatewayFromEnv()
		writeJSON(w, http.StatusOK, map[string]any{"gateway": gw != "" && key != ""})
	})
	mux.HandleFunc("/chat/send", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			methodNotAllowed(w, "POST")
			return
		}
		handleChatSend(w, r, client)
	})
}

func gatewayFromEnv() (string, string) {
	return strings.TrimRight(strings.TrimSpace(os.Getenv("GATEWAY_URL")), "/"), strings.TrimSpace(os.Getenv("GATEWAY_KEY"))
}

func isLoopback(remote string) bool {
	host, _, err := net.SplitHostPort(remote)
	if err != nil {
		host = remote
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func handleChatSend(w http.ResponseWriter, r *http.Request, client *http.Client) {
	// The gateway key lives in this process; only let this machine spend it.
	if !isLoopback(r.RemoteAddr) {
		writeError(w, http.StatusForbidden, "/chat/send only accepts requests from this machine.")
		return
	}
	gw, key := gatewayFromEnv()
	if gw == "" || key == "" {
		writeError(w, http.StatusBadRequest, "Set GATEWAY_URL and GATEWAY_KEY before starting the service to send messages.")
		return
	}
	settings := estimator.LoadSettings()
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, settings.MaxBodyBytes))
	if err != nil {
		writeError(w, http.StatusRequestEntityTooLarge, err.Error())
		return
	}
	var meta struct {
		Model string `json:"model"`
	}
	if json.Unmarshal(body, &meta) != nil || meta.Model == "" {
		writeError(w, http.StatusUnprocessableEntity, "Request must be a JSON object with a model.")
		return
	}
	claude := strings.HasPrefix(strings.ToLower(meta.Model), "claude")
	url := gw + "/v1/chat/completions"
	if claude {
		url = gw + "/v1/messages"
	}
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	req.Header.Set("Content-Type", "application/json")
	if claude {
		req.Header.Set("x-api-key", key)
		req.Header.Set("anthropic-version", "2023-06-01")
	} else {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Minute}
	}
	resp, err := client.Do(req)
	if err != nil {
		writeError(w, http.StatusBadGateway, "gateway: "+err.Error())
		return
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))

	var out struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		Choices []struct {
			Message struct {
				Content any `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage map[string]any `json:"usage"`
		Error any            `json:"error"`
	}
	_ = json.Unmarshal(raw, &out)
	reply := ""
	for _, c := range out.Content {
		if c.Type == "text" {
			reply += c.Text
		}
	}
	if len(out.Choices) > 0 {
		if s, ok := out.Choices[0].Message.Content.(string); ok {
			reply = s
		}
	}
	num := func(k string) int {
		if f, ok := out.Usage[k].(float64); ok {
			return int(f)
		}
		return 0
	}
	actual := -1
	if out.Usage != nil {
		if claude {
			actual = num("input_tokens") + num("cache_read_input_tokens") + num("cache_creation_input_tokens")
		} else {
			actual = num("prompt_tokens")
		}
	}
	res := map[string]any{"status": resp.StatusCode, "reply": reply, "actual_input": actual, "usage": out.Usage}
	if resp.StatusCode >= 400 || out.Usage == nil {
		res["error"] = truncate(strings.TrimSpace(string(raw)), 500)
	}
	writeJSON(w, http.StatusOK, res)
}
