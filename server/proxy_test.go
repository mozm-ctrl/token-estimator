package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func fakeGateway(t *testing.T) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch {
		case r.URL.Path == "/v1/models":
			w.Write([]byte(`{"data":[]}`))
		case r.Header.Get("x-api-key") == "bad":
			w.WriteHeader(401)
			w.Write([]byte(`{"error":{"message":"invalid key"}}`))
		case strings.Contains(string(body), `"stream":true`) && r.URL.Path == "/v1/messages":
			w.Header().Set("Content-Type", "text/event-stream")
			w.Write([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":7,\"output_tokens\":1}}}\n\n"))
			w.(http.Flusher).Flush()
			w.Write([]byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n\n"))
		case r.URL.Path == "/v1/messages":
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"usage":{"input_tokens":15,"output_tokens":9}}`))
		case strings.Contains(string(body), `"stream":true`):
			w.Header().Set("Content-Type", "text/event-stream")
			w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
			w.Write([]byte("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n"))
		default:
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"usage":{"prompt_tokens":5,"completion_tokens":2}}`))
		}
	}))
}

func TestProxyComparesUsage(t *testing.T) {
	gw := fakeGateway(t)
	defer gw.Close()
	var out, jsonl bytes.Buffer
	p, err := NewProxy(gw.URL, &out, &jsonl)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(p)
	defer ts.Close()

	send := func(path, key, body string) string {
		req, _ := http.NewRequest("POST", ts.URL+path, strings.NewReader(body))
		req.Header.Set("x-api-key", key)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return string(b)
	}
	claude := `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"今天是星期几？"}]}`
	if got := send("/v1/messages", "k", claude); !strings.Contains(got, `"input_tokens":15`) {
		t.Fatalf("response not passed through: %s", got)
	}
	if got := send("/v1/messages", "k", strings.Replace(claude, `"model"`, `"stream":true,"model"`, 1)); !strings.Contains(got, "message_delta") {
		t.Fatalf("stream not passed through: %s", got)
	}
	send("/v1/chat/completions", "k", `{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	send("/v1/chat/completions", "k", `{"model":"gemini-3.6-flash","messages":[{"role":"user","content":"hi"}]}`)
	send("/v1/messages", "bad", claude)
	resp, err := http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("pass-through GET failed: %v", err)
	}

	var recs []ProxyRecord
	for _, line := range strings.Split(strings.TrimSpace(jsonl.String()), "\n") {
		var r ProxyRecord
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		recs = append(recs, r)
	}
	if len(recs) != 5 {
		t.Fatalf("want 5 records, got %d:\n%s", len(recs), out.String())
	}
	want := []struct{ actual, out, est int }{{15, 9, 16}, {110, 42, 16}, {12, 3, -2}, {5, 2, -2}, {-1, 0, 16}}
	for i, w := range want {
		r := recs[i]
		if r.Actual != w.actual || r.Output != w.out || (w.est >= 0 && r.Estimated != w.est) || r.Estimated < 0 {
			t.Errorf("record %d: %+v", i, r)
		}
	}
	if recs[1].CacheRead != 100 || recs[1].CacheWrite != 7 {
		t.Errorf("cache fields: %+v", recs[1])
	}
	if recs[4].Status != 401 || !strings.Contains(recs[4].Note, "gateway error") {
		t.Errorf("error record: %+v", recs[4])
	}
}

func TestProxyResponsesStream(t *testing.T) {
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"usage\":null}}\n\n"))
		w.Write([]byte("event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1864,\"output_tokens\":21}}}\n\n"))
	}))
	defer gw.Close()
	var out, jsonl bytes.Buffer
	p, _ := NewProxy(gw.URL, &out, &jsonl)
	ts := httptest.NewServer(p)
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/responses", "application/json",
		strings.NewReader(`{"model":"gpt-5.6-sol","stream":true,"input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	io.ReadAll(resp.Body)
	resp.Body.Close()
	var r ProxyRecord
	if err := json.Unmarshal(bytes.TrimSpace(jsonl.Bytes()), &r); err != nil {
		t.Fatalf("%v: %s", err, jsonl.String())
	}
	if r.Actual != 1864 || r.Output != 21 || r.Estimated <= 0 || r.Provider != "openai" {
		t.Fatalf("record %+v", r)
	}
}

func TestProxyLargeImageResponse(t *testing.T) {
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"data":[{"b64_json":"` + strings.Repeat("A", 3<<20) + `"}],"usage":{"input_tokens":12,"input_tokens_details":{"text_tokens":12},"output_tokens":408}}`))
	}))
	defer gw.Close()
	var out, jsonl bytes.Buffer
	p, _ := NewProxy(gw.URL, &out, &jsonl)
	ts := httptest.NewServer(p)
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/v1/images/generations", "application/json",
		strings.NewReader(`{"model":"gpt-image-2","prompt":"一只在沙发上睡觉的橘猫","size":"1024x1536","quality":"low"}`))
	if err != nil {
		t.Fatal(err)
	}
	n, _ := io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if n < 3<<20 {
		t.Fatalf("body truncated: %d", n)
	}
	var r ProxyRecord
	if err := json.Unmarshal(bytes.TrimSpace(jsonl.Bytes()), &r); err != nil {
		t.Fatal(err)
	}
	if r.Actual != 12 || r.Output != 408 || r.Estimated != 12 {
		t.Fatalf("record %+v", r)
	}
}
