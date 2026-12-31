package asr

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strings"
)

// ReadAIFF is ReadWAV for an uncompressed AIFF or AIFF-C file: its sound as
// 16-bit little-endian PCM, with its rate and channels. Windows' codecs read
// neither container.
func ReadAIFF(data []byte) (pcm []byte, rate, channels int, err error) {
	if len(data) < 12 || string(data[:4]) != "FORM" || (string(data[8:12]) != "AIFF" && string(data[8:12]) != "AIFC") {
		return nil, 0, 0, errors.New("not an AIFF file")
	}
	bits, big, float := 0, true, false
	for p := 12; p+8 <= len(data); {
		id, size := string(data[p:p+4]), int(binary.BigEndian.Uint32(data[p+4:p+8]))
		body := data[p+8:]
		size = min(size, len(body))
		switch id {
		case "COMM":
			if size < 18 {
				return nil, 0, 0, errors.New("short COMM chunk")
			}
			channels, bits, rate = int(binary.BigEndian.Uint16(body[0:2])), int(binary.BigEndian.Uint16(body[6:8])), extended(body[8:18])
			if size >= 22 { // AIFF-C names its encoding
				switch string(body[18:22]) {
				case "NONE", "twos":
				case "sowt":
					big = false
				case "fl32", "FL32":
					float = true
				default:
					return nil, 0, 0, fmt.Errorf("compressed AIFF (%q)", body[18:22])
				}
			}
		case "SSND":
			if bits == 0 || size < 8 {
				return nil, 0, 0, errors.New("no COMM chunk before the sound")
			}
			pcm, err = pcm16(body[8+binary.BigEndian.Uint32(body[0:4]):size], bits, big, float)
			return pcm, rate, channels, err
		}
		p += 8 + size + size%2
	}
	return nil, 0, 0, errors.New("no SSND chunk")
}

// ReadCAF is ReadAIFF for a Core Audio file of linear PCM.
func ReadCAF(data []byte) (pcm []byte, rate, channels int, err error) {
	if len(data) < 8 || string(data[:4]) != "caff" {
		return nil, 0, 0, errors.New("not a CAF file")
	}
	bits, big, float := 0, true, false
	for p := 8; p+12 <= len(data); {
		id, size := string(data[p:p+4]), int64(binary.BigEndian.Uint64(data[p+4:p+12]))
		body := data[p+12:]
		if size < 0 || size > int64(len(body)) { // -1: the data runs to the end
			size = int64(len(body))
		}
		switch id {
		case "desc":
			if size < 32 {
				return nil, 0, 0, errors.New("short desc chunk")
			}
			if format := string(body[8:12]); format != "lpcm" {
				return nil, 0, 0, fmt.Errorf("compressed CAF (%q)", format)
			}
			flags := binary.BigEndian.Uint32(body[12:16])
			float, big = flags&1 != 0, flags&2 == 0
			rate = int(math.Float64frombits(binary.BigEndian.Uint64(body[0:8])))
			channels, bits = int(binary.BigEndian.Uint32(body[24:28])), int(binary.BigEndian.Uint32(body[28:32]))
		case "data":
			if bits == 0 || size < 4 {
				return nil, 0, 0, errors.New("no desc chunk before the sound")
			}
			pcm, err = pcm16(body[4:size], bits, big, float)
			return pcm, rate, channels, err
		}
		p += 12 + int(size)
	}
	return nil, 0, 0, errors.New("no data chunk")
}

// extended is an 80-bit IEEE 754 extended number, AIFF's sample rate.
func extended(b []byte) int {
	exp := int(binary.BigEndian.Uint16(b[0:2])&0x7fff) - 16383 - 63
	return int(math.Ldexp(float64(binary.BigEndian.Uint64(b[2:10])), exp) + 0.5)
}

// pcm16 is raw samples as 16-bit little-endian: integers keep their top 16
// bits, floats are scaled.
func pcm16(raw []byte, bits int, big, float bool) ([]byte, error) {
	width := bits / 8
	if bits%8 != 0 || width < 1 || width > 4 || float && width != 4 {
		return nil, fmt.Errorf("%d-bit samples", bits)
	}
	out := make([]byte, len(raw)/width*2)
	for i := range len(raw) / width {
		s := raw[i*width : (i+1)*width]
		var v int16
		switch {
		case float:
			u := binary.BigEndian.Uint32(s)
			if !big {
				u = binary.LittleEndian.Uint32(s)
			}
			v = int16(max(-1, min(1, float64(math.Float32frombits(u)))) * 32767)
		default: // the two most significant bytes; 8-bit samples are signed
			hi, lo := s[0], byte(0)
			if !big {
				hi = s[width-1]
			}
			if width > 1 && big {
				lo = s[1]
			} else if width > 1 {
				lo = s[width-2]
			}
			v = int16(uint16(hi)<<8 | uint16(lo))
		}
		binary.LittleEndian.PutUint16(out[2*i:], uint16(v))
	}
	return out, nil
}

// ErrNotPCMFile is ReadPCMFile's answer for a name it has no reader for.
var ErrNotPCMFile = errors.New("not a WAV, AIFF or CAF file")

// ReadPCMFile reads data, the file name, with the reader its extension
// names: WAV, AIFF (.aif, .aiff, .aifc) or CAF.
func ReadPCMFile(name string, data []byte) (pcm []byte, rate, channels int, err error) {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".wav":
		return ReadWAV(data)
	case ".aif", ".aiff", ".aifc":
		return ReadAIFF(data)
	case ".caf":
		return ReadCAF(data)
	}
	return nil, 0, 0, ErrNotPCMFile
}
