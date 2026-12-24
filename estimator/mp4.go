package estimator

import (
	"encoding/binary"
)

// MediaInfo is what the MP4/MOV parser reads from a file's headers.
type MediaInfo struct {
	VideoSeconds float64 // longest video track
	AudioSeconds float64 // longest audio track
}

// Seconds is the overall duration (longest track).
func (m MediaInfo) Seconds() float64 {
	if m.VideoSeconds > m.AudioSeconds {
		return m.VideoSeconds
	}
	return m.AudioSeconds
}

// MP4Info reads track durations from an ISO-BMFF file (MP4, MOV, M4A, 3GP).
// Only box headers are walked; no media is decoded. ok is false when the data
// is not ISO-BMFF or has no moov box.
func MP4Info(data []byte) (MediaInfo, bool) {
	moov, ok := findBox(data, "moov")
	if !ok {
		return MediaInfo{}, false
	}
	var info MediaInfo
	found := false
	eachBox(moov, func(typ string, trak []byte) {
		if typ != "trak" {
			return
		}
		mdia, ok := findBox(trak, "mdia")
		if !ok {
			return
		}
		hdlr, ok1 := findBox(mdia, "hdlr")
		mdhd, ok2 := findBox(mdia, "mdhd")
		if !ok1 || !ok2 || len(hdlr) < 12 {
			return
		}
		secs, ok := mdhdSeconds(mdhd)
		if !ok {
			return
		}
		switch string(hdlr[8:12]) {
		case "vide":
			if secs > info.VideoSeconds {
				info.VideoSeconds = secs
			}
			found = true
		case "soun":
			if secs > info.AudioSeconds {
				info.AudioSeconds = secs
			}
			found = true
		}
	})
	return info, found
}

func mdhdSeconds(b []byte) (float64, bool) {
	if len(b) < 4 {
		return 0, false
	}
	var scale uint32
	var dur uint64
	if b[0] == 1 { // version 1: 64-bit times
		if len(b) < 32 {
			return 0, false
		}
		scale = binary.BigEndian.Uint32(b[20:24])
		dur = binary.BigEndian.Uint64(b[24:32])
	} else {
		if len(b) < 20 {
			return 0, false
		}
		scale = binary.BigEndian.Uint32(b[12:16])
		dur = uint64(binary.BigEndian.Uint32(b[16:20]))
	}
	if scale == 0 || dur == 0xFFFFFFFF || dur == 0xFFFFFFFFFFFFFFFF {
		return 0, false
	}
	return float64(dur) / float64(scale), true
}

// eachBox calls fn for every box directly inside b. Malformed sizes stop the walk.
func eachBox(b []byte, fn func(typ string, body []byte)) {
	for i := 0; i+8 <= len(b); {
		size := uint64(binary.BigEndian.Uint32(b[i : i+4]))
		typ := string(b[i+4 : i+8])
		header := uint64(8)
		switch size {
		case 1:
			if i+16 > len(b) {
				return
			}
			size = binary.BigEndian.Uint64(b[i+8 : i+16])
			header = 16
		case 0:
			size = uint64(len(b) - i)
		}
		if size < header || uint64(i)+size > uint64(len(b)) {
			return
		}
		fn(typ, b[uint64(i)+header:uint64(i)+size])
		i += int(size)
	}
}

func findBox(b []byte, typ string) ([]byte, bool) {
	var out []byte
	found := false
	eachBox(b, func(t string, body []byte) {
		if !found && t == typ {
			out, found = body, true
		}
	})
	return out, found
}
