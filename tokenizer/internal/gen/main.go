// Command gen converts tiktoken vocabulary files (base64 token + rank per
// line) into the compact binary format read by package tokenizer.
//
// Format (little endian):
//
//	magic "TKV1" | uint32 n | uint32 offsets[n+1] | token bytes
//
// Token i occupies bytes[offsets[i]:offsets[i+1]] and has rank i.
//
//	go run ./tokenizer/internal/gen <in.tiktoken> <out.bin>
package main

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: gen <in.tiktoken> <out.bin>")
		os.Exit(2)
	}
	if err := run(os.Args[1], os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(in, out string) error {
	f, err := os.Open(in)
	if err != nil {
		return err
	}
	defer f.Close()

	var tokens [][]byte
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		parts := strings.Split(line, " ")
		if len(parts) != 2 {
			return fmt.Errorf("bad line %q", line)
		}
		tok, err := base64.StdEncoding.DecodeString(parts[0])
		if err != nil {
			return err
		}
		rank, err := strconv.Atoi(parts[1])
		if err != nil {
			return err
		}
		if rank != len(tokens) {
			return fmt.Errorf("ranks must be contiguous from 0: got %d at line %d", rank, len(tokens)+1)
		}
		tokens = append(tokens, tok)
	}
	if err := sc.Err(); err != nil {
		return err
	}

	var buf bytes.Buffer
	buf.WriteString("TKV1")
	le := binary.LittleEndian
	var u32 [4]byte
	put := func(v uint32) { le.PutUint32(u32[:], v); buf.Write(u32[:]) }
	put(uint32(len(tokens)))
	off := uint32(0)
	for _, t := range tokens {
		put(off)
		off += uint32(len(t))
	}
	put(off)
	for _, t := range tokens {
		buf.Write(t)
	}
	return os.WriteFile(out, buf.Bytes(), 0o644)
}
