// Package tokenizer counts OpenAI tiktoken tokens (o200k_base, cl100k_base)
// with a small binary and memory footprint.
//
// It is its own loader: only the two vocabularies the service uses are
// embedded, gzip-compressed, and each one is decompressed the first time it is
// needed (sync.Once per vocabulary). Counting only needs "bytes -> rank", so
// after decompression the package keeps one flat copy of the token bytes plus
// an open-addressing hash index of uint32 slots. The pre-tokenisation regex
// and the BPE merge loop are the same as tiktoken's, and tests compare the
// output with tiktoken-go (a test-only dependency).
package tokenizer

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"hash/maphash"
	"io"
	"math"
	"sync"

	"github.com/dlclark/regexp2"
)

// Gzip-compressed vocabularies (format: see tokenizer/internal/gen).
var (
	//go:embed data/o200k_base.bin.gz
	o200kGz string
	//go:embed data/cl100k_base.bin.gz
	cl100kGz string
)

// Pre-tokenisation patterns, identical to tiktoken's.
var patterns = map[string]string{
	"cl100k_base": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
	"o200k_base": `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?` +
		`|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?` +
		`|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
}

const emptySlot = math.MaxUint32

// Encoding is a read-only, concurrency-safe tokenizer for one vocabulary.
type Encoding struct {
	name    string
	offsets []uint32 // n+1 offsets into tokens
	tokens  string   // concatenated token bytes
	n       int
	slots   []uint32 // hash index: rank or emptySlot
	mask    uint64
	seed    maphash.Seed
	re      *regexp2.Regexp
}

// vocab loads one embedded vocabulary at most once.
type vocab struct {
	gz   string
	once sync.Once
	enc  *Encoding
	err  error
}

var vocabs = map[string]*vocab{
	"o200k_base":  {gz: o200kGz},
	"cl100k_base": {gz: cl100kGz},
}

// Get returns the named encoding ("o200k_base" or "cl100k_base"). The
// vocabulary is decompressed and indexed on the first call for that name.
func Get(name string) (*Encoding, error) {
	v, ok := vocabs[name]
	if !ok {
		return nil, fmt.Errorf("tokenizer: unknown encoding %q", name)
	}
	v.once.Do(func() { v.enc, v.err = load(name, v.gz) })
	return v.enc, v.err
}

// Loaded reports whether the named vocabulary has been loaded (it never
// triggers a load).
func Loaded(name string) bool {
	loadedMu.Lock()
	defer loadedMu.Unlock()
	return loaded[name]
}

var (
	loadedMu sync.Mutex
	loaded   = map[string]bool{}
)

// MustGet is Get that panics on error (vocabularies are embedded, so an error
// means a broken build).
func MustGet(name string) *Encoding {
	e, err := Get(name)
	if err != nil {
		panic(err)
	}
	return e
}

func load(name, gz string) (*Encoding, error) {
	zr, err := gzip.NewReader(bytes.NewReader([]byte(gz)))
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %s: %w", name, err)
	}
	data, err := io.ReadAll(zr)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %s: %w", name, err)
	}
	if len(data) < 8 || string(data[:4]) != "TKV2" {
		return nil, fmt.Errorf("tokenizer: bad data file for %s", name)
	}
	n := int(binary.LittleEndian.Uint32(data[4:8]))
	lensEnd := 8 + n
	if lensEnd > len(data) {
		return nil, fmt.Errorf("tokenizer: truncated data file for %s", name)
	}
	offsets := make([]uint32, n+1)
	off := uint32(0)
	for i, l := range data[8:lensEnd] {
		offsets[i] = off
		off += uint32(l)
	}
	offsets[n] = off
	tokens := data[lensEnd:]
	if int(off) != len(tokens) {
		return nil, fmt.Errorf("tokenizer: corrupt data file for %s", name)
	}
	re, err := regexp2.Compile(patterns[name], regexp2.None)
	if err != nil {
		return nil, err
	}
	e := &Encoding{
		name:    name,
		offsets: offsets,
		tokens:  string(tokens),
		n:       n,
		seed:    maphash.MakeSeed(),
		re:      re,
	}
	e.buildIndex()
	loadedMu.Lock()
	loaded[name] = true
	loadedMu.Unlock()
	return e, nil
}

func (e *Encoding) offset(i int) uint32 { return e.offsets[i] }

func (e *Encoding) token(rank uint32) string {
	return e.tokens[e.offset(int(rank)):e.offset(int(rank)+1)]
}

func (e *Encoding) buildIndex() {
	size := 1
	for size < e.n*2 { // load factor <= 0.5
		size <<= 1
	}
	e.slots = make([]uint32, size)
	for i := range e.slots {
		e.slots[i] = emptySlot
	}
	e.mask = uint64(size - 1)
	for r := 0; r < e.n; r++ {
		h := maphash.String(e.seed, e.token(uint32(r))) & e.mask
		for e.slots[h] != emptySlot {
			h = (h + 1) & e.mask
		}
		e.slots[h] = uint32(r)
	}
}

// rank returns the rank of piece, or -1 when it is not a token.
func (e *Encoding) rank(piece []byte) int {
	h := maphash.Bytes(e.seed, piece) & e.mask
	for {
		r := e.slots[h]
		if r == emptySlot {
			return -1
		}
		if e.token(r) == string(piece) {
			return int(r)
		}
		h = (h + 1) & e.mask
	}
}

// Name returns the vocabulary name.
func (e *Encoding) Name() string { return e.name }

// Count returns the number of tokens in text, with special-token text encoded
// as ordinary text (same as tiktoken encode(..., disallowed_special=())).
func (e *Encoding) Count(text string) int {
	if text == "" {
		return 0
	}
	n := 0
	runes := []rune(text)
	m, _ := e.re.FindRunesMatch(runes)
	for m != nil {
		piece := []byte(string(runes[m.Index : m.Index+m.Length]))
		if e.rank(piece) >= 0 {
			n++
		} else {
			n += e.bpeCount(piece)
		}
		m, _ = e.re.FindNextMatch(m)
	}
	return n
}

// Encode returns token ranks (used by tests to compare with tiktoken).
func (e *Encoding) Encode(text string) []int {
	var out []int
	if text == "" {
		return out
	}
	runes := []rune(text)
	m, _ := e.re.FindRunesMatch(runes)
	for m != nil {
		piece := []byte(string(runes[m.Index : m.Index+m.Length]))
		if r := e.rank(piece); r >= 0 {
			out = append(out, r)
		} else {
			for _, p := range e.bpeMerge(piece) {
				out = append(out, e.rank(piece[p[0]:p[1]]))
			}
		}
		m, _ = e.re.FindNextMatch(m)
	}
	return out
}

func (e *Encoding) bpeCount(piece []byte) int {
	if len(piece) == 1 {
		return 1
	}
	return len(e.bpeMerge(piece))
}

// bpeMerge is tiktoken's byte_pair_merge: repeatedly merge the adjacent pair
// with the lowest rank. Returns [start,end) byte ranges of the final tokens.
func (e *Encoding) bpeMerge(piece []byte) [][2]int {
	type part struct{ start, rank int }
	parts := make([]part, len(piece)+1)
	for i := range parts {
		parts[i] = part{i, math.MaxInt}
	}
	getRank := func(i, skip int) int {
		if i+skip+2 < len(parts) {
			if r := e.rank(piece[parts[i].start:parts[i+skip+2].start]); r >= 0 {
				return r
			}
		}
		return math.MaxInt
	}
	for i := 0; i < len(parts)-2; i++ {
		parts[i].rank = getRank(i, 0)
	}
	for len(parts) > 1 {
		minRank, minIdx := math.MaxInt, -1
		for i := 0; i < len(parts)-1; i++ {
			if parts[i].rank < minRank {
				minRank, minIdx = parts[i].rank, i
			}
		}
		if minIdx < 0 {
			break
		}
		i := minIdx
		parts[i].rank = getRank(i, 1)
		if i > 0 {
			parts[i-1].rank = getRank(i-1, 1)
		}
		parts = append(parts[:i+1], parts[i+2:]...)
	}
	out := make([][2]int, 0, len(parts)-1)
	for i := 0; i < len(parts)-1; i++ {
		out = append(out, [2]int{parts[i].start, parts[i+1].start})
	}
	return out
}
