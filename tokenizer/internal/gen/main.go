// Command gen converts tiktoken vocabulary files (base64 token + rank per
// line) into the gzip-compressed binary format embedded by package tokenizer.
//
// Format before compression (little endian):
//
//	magic "TKV2" | uint32 n | uint8 len[n] | token bytes
//
// Token i has rank i and occupies the len[i] bytes after token i-1 (every
// tiktoken token is 1..255 bytes long). Storing lengths instead of offsets
// keeps the file small; the loader rebuilds offsets when it decompresses.
//
//	go run ./tokenizer/internal/gen <in.tiktoken> <out.bin.gz>
package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: gen <in.tiktoken> <out.bin.gz>")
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

	var raw bytes.Buffer
	raw.WriteString("TKV2")
	var u32 [4]byte
	binary.LittleEndian.PutUint32(u32[:], uint32(len(tokens)))
	raw.Write(u32[:])
	for i, t := range tokens {
		if len(t) == 0 || len(t) > 255 {
			return fmt.Errorf("token %d has length %d; format needs 1..255", i, len(t))
		}
		raw.WriteByte(byte(len(t)))
	}
	for _, t := range tokens {
		raw.Write(t)
	}

	var buf bytes.Buffer
	zw, err := gzip.NewWriterLevel(&buf, gzip.BestCompression)
	if err != nil {
		return err
	}
	if _, err := zw.Write(raw.Bytes()); err != nil {
		return err
	}
	if err := zw.Close(); err != nil {
		return err
	}
	return os.WriteFile(out, buf.Bytes(), 0o644)
}
