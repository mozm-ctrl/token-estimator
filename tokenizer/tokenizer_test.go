package tokenizer

import (
	"math/rand"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"

	tiktoken "github.com/pkoukk/tiktoken-go"
	tiktokenloader "github.com/pkoukk/tiktoken-go-loader"
)

var (
	refOnce sync.Once
	refs    map[string]*tiktoken.Tiktoken
)

// reference returns tiktoken-go (test-only dependency) for comparison.
func reference(t *testing.T, name string) *tiktoken.Tiktoken {
	t.Helper()
	refOnce.Do(func() {
		tiktoken.SetBpeLoader(tiktokenloader.NewOfflineLoader())
		refs = map[string]*tiktoken.Tiktoken{}
		for _, n := range []string{"o200k_base", "cl100k_base"} {
			e, err := tiktoken.GetEncoding(n)
			if err != nil {
				panic(err)
			}
			refs[n] = e
		}
	})
	return refs[name]
}

var samples = []string{
	"",
	"你好",
	"Hello, world!",
	"What's the capital of France? 顺便讲个笑话。",
	"Paris. 🥖 👨‍👩‍👧‍👦 🇨🇳",
	"You are a helpful assistant. 请用中文回答。",
	"日本語のテキストとカタカナ、ひらがな。한국어 문장도 있습니다.",
	"Привет, как дела? Ελληνικά. العربية. עברית. हिन्दी. ภาษาไทย",
	"func main() {\n\tfmt.Println(\"hi\")\n}\n",
	"    \n\n\t\t   trailing   \r\n",
	"1234567890 3.14159 1e-7 0xFF 1,000,000",
	"<|endoftext|> <|fim_prefix|> <|endofprompt|>",
	"I'M HERE, they'RE there, we'VE been, it'S fine, don'T",
	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
	strings.Repeat("token estimation ", 200),
	`{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}`,
	"https://example.com/path/to/file.jpg?x=1&y=2#frag",
	"mixedCASEWordsAndCamelCase snake_case_words kebab-case-words",
	"\u00e9\u0301 combining marks e\u0301 and ﬁ ligature",
	"invalid utf8: \xff\xfe and lone \xc3",
}

func TestMatchesTiktoken(t *testing.T) {
	for _, name := range []string{"o200k_base", "cl100k_base"} {
		enc := MustGet(name)
		ref := reference(t, name)
		for _, s := range samples {
			want := ref.EncodeOrdinary(s)
			got := enc.Encode(s)
			if len(want) == 0 && len(got) == 0 {
				continue
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("%s %q:\n got  %v\n want %v", name, s, got, want)
			}
			if c := enc.Count(s); c != len(want) {
				t.Errorf("%s %q: Count=%d want %d", name, s, c, len(want))
			}
		}
	}
}

func TestMatchesTiktokenRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	alphabet := []rune("abcXYZ019 \n\t'.,!?-_/你好世界こんにちは한국🙂éß∑€\u0301")
	for _, name := range []string{"o200k_base", "cl100k_base"} {
		enc := MustGet(name)
		ref := reference(t, name)
		for i := 0; i < 2000; i++ {
			n := 1 + rng.Intn(60)
			var sb strings.Builder
			for j := 0; j < n; j++ {
				if rng.Intn(15) == 0 {
					sb.WriteByte(byte(rng.Intn(256))) // raw bytes, often invalid UTF-8
				} else {
					sb.WriteRune(alphabet[rng.Intn(len(alphabet))])
				}
			}
			s := sb.String()
			if got, want := enc.Count(s), len(ref.EncodeOrdinary(s)); got != want {
				t.Fatalf("%s %q: got %d want %d", name, s, got, want)
			}
		}
	}
}

// Real prose from the repo README exercises long, varied input.
func TestMatchesTiktokenOnReadme(t *testing.T) {
	data, err := os.ReadFile("../README.md")
	if err != nil {
		t.Skip("README not found")
	}
	for _, name := range []string{"o200k_base", "cl100k_base"} {
		if got, want := MustGet(name).Count(string(data)), len(reference(t, name).EncodeOrdinary(string(data))); got != want {
			t.Errorf("%s README: got %d want %d", name, got, want)
		}
	}
}

func TestKnownCounts(t *testing.T) {
	if n := MustGet("o200k_base").Count("你好"); n != 1 {
		t.Errorf("o200k 你好 = %d, want 1", n)
	}
	if n := MustGet("cl100k_base").Count("你好"); n != 2 {
		t.Errorf("cl100k 你好 = %d, want 2", n)
	}
}

func TestConcurrent(t *testing.T) {
	enc := MustGet("o200k_base")
	want := enc.Count(samples[3])
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				if got := enc.Count(samples[3]); got != want {
					t.Errorf("got %d want %d", got, want)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestUnknownEncoding(t *testing.T) {
	if _, err := Get("p50k_base"); err == nil {
		t.Fatal("expected error")
	}
}

func BenchmarkCount(b *testing.B) {
	enc := MustGet("o200k_base")
	text := strings.Repeat(samples[3]+" ", 50)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc.Count(text)
	}
}

func TestLazyLoadOnce(t *testing.T) {
	if _, err := Get("p50k_base"); err == nil {
		t.Fatal("p50k_base should not be embedded")
	}
	var wg sync.WaitGroup
	encs := make([]*Encoding, 16)
	for i := range encs {
		wg.Add(1)
		go func(i int) { defer wg.Done(); encs[i] = MustGet("cl100k_base") }(i)
	}
	wg.Wait()
	for _, e := range encs {
		if e != encs[0] {
			t.Fatal("cl100k_base loaded more than once")
		}
	}
	if !Loaded("cl100k_base") {
		t.Fatal("Loaded should report cl100k_base")
	}
}
