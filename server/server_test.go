package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func newServer(t *testing.T) *httptest.Server {
	t.Helper()
	for _, k := range []string{"ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"} {
		os.Unsetenv(k)
	}
	ts := httptest.NewServer(New(nil))
	t.Cleanup(ts.Close)
	return ts
}

func decode(t *testing.T, resp *http.Response) map[string]any {
	t.Helper()
	defer resp.Body.Close()
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestHealth(t *testing.T) {
	ts := newServer(t)
	resp, err := http.Get(ts.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	out := decode(t, resp)
	if out["status"] != "ok" {
		t.Fatalf("%v", out)
	}
	api := out["official_api"].(map[string]any)
	if api["claude"] != false || api["gemini"] != false {
		t.Fatalf("%v", api)
	}
}

func TestEstimateIssueExample(t *testing.T) {
	ts := newServer(t)
	body := `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"你好"}],"temperature":0.7}`
	resp, err := http.Post(ts.URL+"/v1/tokens/estimate", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	out := decode(t, resp)
	want := map[string]any{
		"provider": "openai", "model": "gpt-4o-mini", "input_tokens": 8.0,
		"max_output_tokens": nil, "method": "local_estimate",
	}
	for k, v := range want {
		if out[k] != v {
			t.Errorf("%s: got %v want %v", k, out[k], v)
		}
	}
	bd := out["breakdown"].(map[string]any)
	if bd["text"] != 1.0 || bd["overhead"] != 7.0 {
		t.Errorf("breakdown %v", bd)
	}
	if _, ok := out["warnings"]; ok {
		t.Error("warnings should be omitted")
	}
}

func TestQueryParams(t *testing.T) {
	ts := newServer(t)
	post := func(query, body string) (int, map[string]any) {
		resp, err := http.Post(ts.URL+"/v1/tokens/estimate"+query, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		return resp.StatusCode, decode(t, resp)
	}
	plain := `{"model":"x","messages":[{"role":"user","content":"hello"}]}`

	if code, out := post("?provider=claude", plain); code != 200 || out["provider"] != "claude" {
		t.Errorf("provider override: %d %v", code, out)
	}
	if code, _ := post("?provider=nope", plain); code != 400 {
		t.Errorf("bad provider: %d", code)
	}
	video := `{"contents":[{"parts":[{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"}}]}]}`
	if code, out := post("?video_duration=30", video); code != 200 || out["breakdown"].(map[string]any)["video"] != 7890.0 {
		t.Errorf("video_duration: %d %v", code, out)
	}
	if code, _ := post("?video_duration=-1", video); code != 422 {
		t.Errorf("negative video_duration: %d", code)
	}
	if code, _ := post("?official=maybe", plain); code != 422 {
		t.Errorf("bad official: %d", code)
	}
}

func TestBadRequests(t *testing.T) {
	ts := newServer(t)
	for _, body := range []string{`not json`, `[1,2]`, `{"a":1} trailing`, ``} {
		resp, err := http.Post(ts.URL+"/v1/tokens/estimate", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != 422 {
			t.Errorf("%q: status %d", body, resp.StatusCode)
		}
	}
	resp, err := http.Get(ts.URL + "/v1/tokens/estimate")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 405 {
		t.Errorf("GET estimate: %d", resp.StatusCode)
	}
}

func postBody(t *testing.T, ts *httptest.Server, query, body string) (int, map[string]any) {
	t.Helper()
	resp, err := http.Post(ts.URL+"/v1/tokens/estimate"+query, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, decode(t, resp)
}

func TestUnrecognizedFormatReturns400(t *testing.T) {
	ts := newServer(t)
	for _, body := range []string{`{}`, `{"model":"gpt-4o","prompt":"hi"}`} {
		code, out := postBody(t, ts, "", body)
		detail, _ := out["detail"].(string)
		if code != 400 || !strings.Contains(detail, "Unrecognized request format") {
			t.Errorf("%s: %d %v", body, code, out)
		}
		if _, has := out["input_tokens"]; has {
			t.Errorf("%s: error response carries input_tokens: %v", body, out)
		}
	}
}

func TestUnsupportedVideoWarning(t *testing.T) {
	ts := newServer(t)
	code, out := postBody(t, ts, "", `{"model":"gpt-4o","messages":[{"role":"user","content":[
		{"type":"text","text":"hi"},{"type":"video_url","video_url":{"url":"https://example.com/v.mp4"}}]}]}`)
	warnings, _ := out["warnings"].([]any)
	if code != 200 || len(warnings) != 1 || !strings.Contains(warnings[0].(string), "does not support video") {
		t.Fatalf("%d %v", code, out)
	}
}

func TestGeminiBodyVideoDuration(t *testing.T) {
	ts := newServer(t)
	body := `{"video_duration":60,"contents":[{"parts":[{"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4"}}]}]}`
	code, out := postBody(t, ts, "", body)
	bd, _ := out["breakdown"].(map[string]any)
	if code != 200 || bd["video"] != float64(60*263) || out["warnings"] != nil {
		t.Fatalf("%d %v", code, out)
	}
	if code, _ := postBody(t, ts, "?video_duration=10", body); code != 200 {
		t.Fatalf("query + body: %d", code)
	}
	code, out = postBody(t, ts, "", `{"video_duration":-5,"contents":[{"parts":[{"text":"hi"}]}]}`)
	if code != 422 {
		t.Fatalf("negative body video_duration: %d %v", code, out)
	}
}

func TestDefaultMaxBodyBytes(t *testing.T) {
	os.Unsetenv("MAX_BODY_BYTES")
	ts := newServer(t)
	pad := strings.Repeat("a", 20*1024*1024)
	resp, err := http.Post(ts.URL+"/v1/tokens/estimate", "application/json",
		strings.NewReader(`{"contents":[{"parts":[{"text":"`+pad+`"}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("21 MB body: %d", resp.StatusCode)
	}
	big := strings.Repeat("a", 19*1024*1024)
	code, _ := postBody(t, ts, "?official=false", `{"contents":[{"parts":[{"text":"`+big+`"}]}]}`)
	if code != 200 {
		t.Fatalf("19 MB body: %d", code)
	}
}
