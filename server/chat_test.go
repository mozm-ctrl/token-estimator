package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestChatPageAndSend(t *testing.T) {
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" || r.Header.Get("x-api-key") != "k" {
			w.WriteHeader(400)
			return
		}
		w.Write([]byte(`{"content":[{"type":"text","text":"你好！"}],"usage":{"input_tokens":5,"cache_read_input_tokens":10,"cache_creation_input_tokens":0,"output_tokens":3}}`))
	}))
	defer gw.Close()
	t.Setenv("GATEWAY_URL", gw.URL)
	t.Setenv("GATEWAY_KEY", "k")
	ts := httptest.NewServer(New(nil))
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/chat")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("GET /chat: %v %v", err, resp)
	}
	page, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(page), "/v1/tokens/estimate") {
		t.Fatal("chat page missing estimate call")
	}
	resp, err = http.Post(ts.URL+"/chat/send", "application/json",
		strings.NewReader(`{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	got, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(got), `"reply":"你好！"`) || !strings.Contains(string(got), `"actual_input":15`) {
		t.Fatalf("send: %s", got)
	}
}

func TestChatSendNeedsGateway(t *testing.T) {
	t.Setenv("GATEWAY_URL", "")
	t.Setenv("GATEWAY_KEY", "")
	ts := httptest.NewServer(New(nil))
	defer ts.Close()
	resp, _ := http.Post(ts.URL+"/chat/send", "application/json", strings.NewReader(`{"model":"gpt-4o"}`))
	if resp.StatusCode != 400 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	if isLoopback("10.0.0.5:1234") || !isLoopback("127.0.0.1:1") || !isLoopback("[::1]:1") {
		t.Fatal("isLoopback")
	}
}
