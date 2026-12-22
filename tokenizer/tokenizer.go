// Package tokenizer counts OpenAI tiktoken tokens (o200k_base, cl100k_base)
// with a small memory footprint.
//
// tiktoken-go keeps an encoder map, a decoder map and a sorted token list per
// vocabulary (~34 MB of heap for both). Counting only needs "bytes -> rank",
// so this package reads the vocabulary straight out of the binary's embedded
// data and adds an open-addressing hash index of uint32 slots (~0.8–1.6 MB per
// vocabulary). The pre-tokenisation regex and the BPE merge loop are the same
// as tiktoken's, and tests compare the output with tiktoken-go.
package tokenizer

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"hash/maphash"
	"math"
	"sync"

	"github.com/dlclark/regexp2"
)

// Embedded as strings so the data stays in the binary's read-only section
// (no heap copy; pages are only touched when used).
var (
	//go:embed data/o200k_base.bin
	o200kData string
	//go:embed data/cl100k_base.bin
	cl100kData string
)

var embedded = map[string]string{"o200k_base": o200kData, "cl100k_base": cl100kData}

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
	offsets string // (n+1) little-endian uint32, aliases embedded data
	tokens  string // concatenated token bytes, aliases embedded data
	n       int
	slots   []uint32 // hash index: rank+? or emptySlot
	mask    uint64
	seed    maphash.Seed
	re      *regexp2.Regexp
}

var (
	mu    sync.Mutex
	cache = map[string]*Encoding{}
)

// Get returns the named encoding ("o200k_base" or "cl100k_base"), loading it
// on first use.
func Get(name string) (*Encoding, error) {
	mu.Lock()
	defer mu.Unlock()
	if e, ok := cache[name]; ok {
		return e, nil
	}
	e, err := load(name)
	if err != nil {
		return nil, err
	}
	cache[name] = e
	return e, nil
}

// MustGet is Get that panics on error (vocabularies are embedded, so an error
// means a broken build).
func MustGet(name string) *Encoding {
	e, err := Get(name)
	if err != nil {
		panic(err)
	}
	return e
}

func load(name string) (*Encoding, error) {
	pat, ok := patterns[name]
	if !ok {
		return nil, fmt.Errorf("tokenizer: unknown encoding %q", name)
	}
	data := embedded[name]
	if len(data) < 8 || string(data[:4]) != "TKV1" {
		return nil, fmt.Errorf("tokenizer: bad data file for %s", name)
	}
	n := int(le32(data, 4))
	offEnd := 8 + 4*(n+1)
	if offEnd > len(data) {
		return nil, fmt.Errorf("tokenizer: truncated data file for %s", name)
	}
	re, err := regexp2.Compile(pat, regexp2.None)
	if err != nil {
		return nil, err
	}
	e := &Encoding{
		name:    name,
		offsets: data[8:offEnd],
		tokens:  data[offEnd:],
		n:       n,
		seed:    maphash.MakeSeed(),
		re:      re,
	}
	if int(e.offset(n)) != len(e.tokens) {
		return nil, fmt.Errorf("tokenizer: corrupt data file for %s", name)
	}
	e.buildIndex()
	return e, nil
}

func le32(s string, i int) uint32 {
	return binary.LittleEndian.Uint32([]byte{s[i], s[i+1], s[i+2], s[i+3]})
}

func (e *Encoding) offset(i int) uint32 {
	o := e.offsets[4*i:]
	return uint32(o[0]) | uint32(o[1])<<8 | uint32(o[2])<<16 | uint32(o[3])<<24
}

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
