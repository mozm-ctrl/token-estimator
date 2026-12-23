package estimator

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"reflect"
	"sort"
	"testing"
)

// golden.json holds request bodies and the responses produced by the original
// Python implementation. The Go port must return identical results. The two
// Claude cases were updated when the Claude text estimate was recalibrated
// (SIRI-37); every OpenAI and Gemini case is unchanged.
func TestGoldenMatchesReference(t *testing.T) {
	data, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Cases    map[string]json.RawMessage `json:"cases"`
		Expected map[string]json.RawMessage `json:"expected"`
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(golden.Cases))
	for n := range golden.Cases {
		names = append(names, n)
	}
	sort.Strings(names)
	if len(names) < 15 {
		t.Fatalf("expected at least 15 golden cases, got %d", len(names))
	}

	settings := testSettings()
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			res, err := EstimateJSON(context.Background(), golden.Cases[name], Options{UseOfficial: true, Settings: &settings})
			if err != nil {
				t.Fatal(err)
			}
			assertSameJSON(t, golden.Expected[name], res)
		})
	}
}

func assertSameJSON(t *testing.T, want json.RawMessage, got any) {
	t.Helper()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(got); err != nil {
		t.Fatal(err)
	}
	var w, g any
	if err := json.Unmarshal(want, &w); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(buf.Bytes(), &g); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(w, g) {
		t.Errorf("mismatch\nwant: %s\ngot:  %s", compact(want), buf.String())
	}
}

func compact(b []byte) string {
	var out bytes.Buffer
	if err := json.Compact(&out, b); err != nil {
		return string(b)
	}
	return out.String()
}

// testSettings ignores the developer's environment so tests are deterministic
// and never call real APIs.
func testSettings() Settings {
	for _, k := range []string{"ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"} {
		os.Unsetenv(k)
	}
	return LoadSettings()
}
