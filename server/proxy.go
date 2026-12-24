package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"token-estimator/estimator"
)

// Proxy is a pass-through reverse proxy to a real gateway. Clients point their
// base URL at it instead of the gateway; every request is forwarded unchanged.
// For model calls (/v1/messages and /v1/chat/completions) it estimates the
// input tokens locally before forwarding, reads the real input usage from the
// gateway's response (plain JSON or a stream), and logs both side by side.
type Proxy struct {
	upstream *url.URL
	rp       *httputil.ReverseProxy
	out      io.Writer // human-readable lines
	jsonl    io.Writer // one JSON record per call; may be nil
	// DumpDir, if set, receives each model-call request body (for debugging
	// estimates). Bodies hold the conversation, so this is off by default.
	DumpDir string
	mu      sync.Mutex
}

// ProxyRecord is one logged comparison.
type ProxyRecord struct {
	Time      string `json:"time"`
	Path      string `json:"path"`
	Model     string `json:"model"`
	Provider  string `json:"provider"`
	Stream    bool   `json:"stream"`
	Status    int    `json:"status"`
	Estimated int    `json:"estimated"`
	// Actual is the gateway's input usage: input_tokens + cache read + cache
	// write for Claude, prompt_tokens for chat completions. -1 when unknown.
	Actual     int    `json:"actual"`
	CacheRead  int    `json:"cache_read,omitempty"`
	CacheWrite int    `json:"cache_write,omitempty"`
	Output     int    `json:"output"`
	Note       string `json:"note,omitempty"`
}

// NewProxy forwards to upstream (e.g. https://gw.opentoken.io). Comparisons are
// written to out and, if jsonl is not nil, appended to it as JSON lines.
func NewProxy(upstream string, out, jsonl io.Writer) (*Proxy, error) {
	u, err := url.Parse(strings.TrimRight(upstream, "/"))
	if err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("invalid upstream URL %q", upstream)
	}
	p := &Proxy{upstream: u, out: out, jsonl: jsonl}
	p.rp = &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(u)
			r.Out.Host = u.Host
			// Let the transport negotiate gzip and decompress, so usage can be read.
			r.Out.Header.Del("Accept-Encoding")
		},
		FlushInterval: -1, // stream responses straight through
		ModifyResponse: func(resp *http.Response) error {
			if rec, ok := resp.Request.Context().Value(recKey{}).(*ProxyRecord); ok {
				rec.Status = resp.StatusCode
				resp.Body = &usageReader{ReadCloser: resp.Body, rec: rec, sse: strings.Contains(
					resp.Header.Get("Content-Type"), "text/event-stream"), done: p.finish}
			}
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if rec, ok := r.Context().Value(recKey{}).(*ProxyRecord); ok {
				rec.Status, rec.Note = http.StatusBadGateway, "upstream error: "+err.Error()
				p.finish(rec)
			}
			http.Error(w, "proxy: upstream error: "+err.Error(), http.StatusBadGateway)
		},
	}
	return p, nil
}

type recKey struct{}

func isModelCall(path string) bool {
	return strings.HasSuffix(path, "/v1/messages") || strings.HasSuffix(path, "/chat/completions") ||
		strings.HasSuffix(path, "/responses") || strings.HasSuffix(path, "/images/generations")
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost || !isModelCall(r.URL.Path) {
		p.rp.ServeHTTP(w, r)
		return
	}
	settings := estimator.LoadSettings()
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, settings.MaxBodyBytes))
	if err != nil {
		http.Error(w, "proxy: "+err.Error(), http.StatusRequestEntityTooLarge)
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))

	rec := &ProxyRecord{Time: time.Now().Format("15:04:05"), Path: r.URL.Path, Estimated: -1, Actual: -1}
	if p.DumpDir != "" {
		name := fmt.Sprintf("%s/%s-%d.json", p.DumpDir, time.Now().Format("150405"), time.Now().UnixNano()%1000000)
		if err := os.WriteFile(name, body, 0o600); err != nil {
			log.Printf("proxy dump: %v", err)
		}
	}
	var meta struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}
	_ = json.Unmarshal(body, &meta)
	rec.Model, rec.Stream = meta.Model, meta.Stream

	opts := estimator.Options{Settings: &settings} // local estimate only
	if strings.HasSuffix(r.URL.Path, "/v1/messages") {
		opts.Provider = "claude"
	}
	if res, err := estimator.EstimateJSON(r.Context(), body, opts); err == nil {
		rec.Estimated, rec.Provider = res.InputTokens, res.Provider
	} else {
		rec.Note = "estimate failed: " + err.Error()
	}
	// Print the estimate before the request is forwarded, so it is visibly
	// known ahead of the gateway's answer; the comparison line follows later.
	p.mu.Lock()
	fmt.Fprintf(p.out, "%s %-22s ->   estimated %6d  (before sending to the gateway)\n", rec.Time, rec.Model, rec.Estimated)
	p.mu.Unlock()
	p.rp.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), recKey{}, rec)))
}

func (p *Proxy) finish(rec *ProxyRecord) {
	p.mu.Lock()
	defer p.mu.Unlock()
	actual, diff := "?", ""
	if rec.Actual >= 0 {
		actual = fmt.Sprint(rec.Actual)
		if rec.Actual > 0 && rec.Estimated >= 0 {
			diff = fmt.Sprintf("%+.1f%%", 100*float64(rec.Estimated-rec.Actual)/float64(rec.Actual))
		}
	}
	cache := ""
	if rec.CacheRead > 0 || rec.CacheWrite > 0 {
		cache = fmt.Sprintf(" (cache read %d, write %d)", rec.CacheRead, rec.CacheWrite)
	}
	note := ""
	if rec.Note != "" {
		note = "  [" + rec.Note + "]"
	}
	fmt.Fprintf(p.out, "%s %-22s %3d  estimated %6d  actual %6s%s  %s  out %d%s\n",
		time.Now().Format("15:04:05"), rec.Model, rec.Status, rec.Estimated, actual, cache, diff, rec.Output, note)
	if p.jsonl != nil {
		b, _ := json.Marshal(rec)
		p.jsonl.Write(append(b, '\n'))
	}
}

// usageReader passes the response through unchanged while picking out usage.
type usageReader struct {
	io.ReadCloser
	rec      *ProxyRecord
	sse      bool
	buf      bytes.Buffer // whole body (JSON) or the current partial line (SSE)
	tail     []byte       // last bytes of a JSON body that outgrew buf (usage is near the end)
	overflow bool
	once     sync.Once
	done     func(*ProxyRecord)
	finished bool
}

const (
	maxUsageBody = 1 << 20 // responses are small; never hold more than 1 MB
	usageTail    = 8 << 10 // for larger bodies, how much of the end to keep
)

func (u *usageReader) Read(b []byte) (int, error) {
	n, err := u.ReadCloser.Read(b)
	if n > 0 {
		if u.sse {
			u.buf.Write(b[:n])
			u.scanLines(false)
		} else if !u.overflow && u.buf.Len()+n <= maxUsageBody {
			u.buf.Write(b[:n])
		} else {
			// Large JSON (e.g. base64 images): keep only the tail, where
			// "usage" sits after the payload.
			if !u.overflow {
				u.overflow = true
				u.tail = append(u.tail, u.buf.Bytes()...)
				u.buf.Reset()
			}
			u.tail = append(u.tail, b[:n]...)
			if len(u.tail) > usageTail {
				u.tail = append([]byte(nil), u.tail[len(u.tail)-usageTail:]...)
			}
		}
	}
	if err == io.EOF {
		u.finish()
	}
	return n, err
}

func (u *usageReader) Close() error {
	u.finish()
	return u.ReadCloser.Close()
}

func (u *usageReader) finish() {
	u.once.Do(func() {
		if u.sse {
			u.scanLines(true)
		} else if u.overflow {
			u.applyEvent(usageFromTail(u.tail))
		} else {
			u.applyEvent(u.buf.Bytes())
		}
		if u.rec.Actual < 0 && u.rec.Note == "" {
			if u.rec.Status >= 400 {
				u.rec.Note = "gateway error: " + truncate(strings.TrimSpace(u.buf.String()), 160)
			} else if u.rec.Stream && strings.HasSuffix(u.rec.Path, "/chat/completions") {
				u.rec.Note = `no usage in stream; send "stream_options":{"include_usage":true}`
			} else {
				u.rec.Note = "no usage in response"
			}
		}
		u.done(u.rec)
	})
}

// scanLines handles complete "data: ..." lines; with final it also handles the rest.
func (u *usageReader) scanLines(final bool) {
	for {
		data := u.buf.Bytes()
		i := bytes.IndexByte(data, '\n')
		if i < 0 {
			if final && len(data) > 0 {
				u.line(data)
				u.buf.Reset()
			} else if u.buf.Len() > maxUsageBody { // a huge line without usage; drop it
				u.buf.Reset()
			}
			return
		}
		u.line(data[:i])
		u.buf.Next(i + 1)
	}
}

func (u *usageReader) line(l []byte) {
	l = bytes.TrimSpace(l)
	if !bytes.HasPrefix(l, []byte("data:")) {
		return
	}
	payload := bytes.TrimSpace(l[5:])
	if !bytes.Contains(payload, []byte("usage")) {
		return
	}
	u.applyEvent(payload)
}

type usageFields struct {
	InputTokens   *int `json:"input_tokens"`
	CacheRead     *int `json:"cache_read_input_tokens"`
	CacheWrite    *int `json:"cache_creation_input_tokens"`
	OutputTokens  *int `json:"output_tokens"`
	PromptTokens  *int `json:"prompt_tokens"`
	CompletionTok *int `json:"completion_tokens"`
}

// applyEvent reads usage from a full JSON response or one stream event
// (Claude message_start / message_delta, or an OpenAI chunk with usage).
func (u *usageReader) applyEvent(b []byte) {
	var ev struct {
		Usage   *usageFields `json:"usage"`
		Message *struct {
			Usage *usageFields `json:"usage"`
		} `json:"message"`
		// Responses API stream: response.completed carries response.usage.
		Response *struct {
			Usage *usageFields `json:"usage"`
		} `json:"response"`
	}
	if json.Unmarshal(b, &ev) != nil {
		return
	}
	us := ev.Usage
	if us == nil && ev.Message != nil {
		us = ev.Message.Usage
	}
	if us == nil && ev.Response != nil {
		us = ev.Response.Usage
	}
	if us == nil {
		return
	}
	rec := u.rec
	if us.PromptTokens != nil {
		rec.Actual = *us.PromptTokens
	}
	if us.InputTokens != nil && us.PromptTokens == nil {
		// Claude: later events may repeat or extend the counts; keep the largest.
		if v := *us.InputTokens; v > 0 || rec.Actual < 0 {
			in := v
			if us.CacheRead != nil {
				rec.CacheRead = max(rec.CacheRead, *us.CacheRead)
			}
			if us.CacheWrite != nil {
				rec.CacheWrite = max(rec.CacheWrite, *us.CacheWrite)
			}
			rec.Actual = max(rec.Actual, in+rec.CacheRead+rec.CacheWrite)
		}
	}
	if us.OutputTokens != nil {
		rec.Output = max(rec.Output, *us.OutputTokens)
	}
	if us.CompletionTok != nil {
		rec.Output = max(rec.Output, *us.CompletionTok)
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

// OpenProxyLog opens (appending) a JSON-lines log file, or returns nil for "".
func OpenProxyLog(path string) (io.Writer, error) {
	if path == "" {
		return nil, nil
	}
	return os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
}

// RunProxy serves the proxy on addr until ctx is done.
func RunProxy(ctx context.Context, addr string, p *Proxy) error {
	srv := &http.Server{Addr: addr, Handler: p, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	log.Printf("compare proxy listening on %s -> %s", addr, p.upstream)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}

// usageFromTail extracts {"usage": {...}} from the end of a JSON document
// whose beginning was dropped: it finds the last "usage" key and its
// balanced object.
func usageFromTail(tail []byte) []byte {
	i := bytes.LastIndex(tail, []byte(`"usage"`))
	if i < 0 {
		return nil
	}
	j := bytes.IndexByte(tail[i:], '{')
	if j < 0 {
		return nil
	}
	start, depth, inStr, esc := i+j, 0, false, false
	for k := start; k < len(tail); k++ {
		c := tail[k]
		switch {
		case esc:
			esc = false
		case c == '\\' && inStr:
			esc = true
		case c == '"':
			inStr = !inStr
		case inStr:
		case c == '{':
			depth++
		case c == '}':
			depth--
			if depth == 0 {
				return append(append([]byte(`{"usage":`), tail[start:k+1]...), '}')
			}
		}
	}
	return nil
}
