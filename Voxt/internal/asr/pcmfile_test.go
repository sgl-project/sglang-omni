package asr

import (
	"bytes"
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

var pcmSamples = []int16{0, 1000, -1000, 32767, -32768, 12345}

// pcmLE is pcmSamples as ReadAIFF and ReadCAF return them.
func pcmLE() []byte {
	out := make([]byte, 2*len(pcmSamples))
	for i, s := range pcmSamples {
		binary.LittleEndian.PutUint16(out[2*i:], uint16(s))
	}
	return out
}

// samples are pcmSamples in bits-wide integers (or float32), big- or little-endian.
func samples(bits int, big, float bool) []byte {
	var b bytes.Buffer
	order := binary.ByteOrder(binary.BigEndian)
	if !big {
		order = binary.LittleEndian
	}
	for _, s := range pcmSamples {
		switch {
		case float:
			binary.Write(&b, order, math.Float32bits(float32(s)/32767))
		case bits == 24 && big:
			b.Write([]byte{byte(uint16(s) >> 8), byte(s), 0x7f})
		case bits == 16:
			binary.Write(&b, order, s)
		}
	}
	return b.Bytes()
}

func chunk(id string, body []byte) []byte {
	head := make([]byte, 8)
	copy(head, id)
	binary.BigEndian.PutUint32(head[4:], uint32(len(body)))
	out := append(head, body...)
	if len(body)%2 == 1 {
		out = append(out, 0)
	}
	return out
}

func aiff(kind, encoding string, bits int, sound []byte) []byte {
	comm := []byte{0, 1, 0, 0, 0, 6, 0, byte(bits), 0x40, 0x0c, 0xfa, 0, 0, 0, 0, 0, 0, 0} // mono, 16000 Hz
	comm = append(comm, encoding...)
	body := append([]byte(kind), chunk("COMM", comm)...)
	body = append(body, chunk("SSND", append(make([]byte, 8), sound...))...)
	return chunk("FORM", body)
}

func caf(format string, flags uint32, bits int, sound []byte) []byte {
	desc := binary.BigEndian.AppendUint64(nil, math.Float64bits(16000))
	desc = append(desc, format...)
	for _, v := range []uint32{flags, uint32(bits / 8), 1, 1, uint32(bits)} {
		desc = binary.BigEndian.AppendUint32(desc, v)
	}
	out := []byte("caff\x00\x01\x00\x00")
	for _, c := range []struct {
		id   string
		body []byte
	}{{"desc", desc}, {"data", append(make([]byte, 4), sound...)}} {
		out = append(out, c.id...)
		out = binary.BigEndian.AppendUint64(out, uint64(len(c.body)))
		out = append(out, c.body...)
	}
	return out
}

// TestReadAIFFAndCAF: Windows' codecs read neither container, and
// `Voxt transcribe` lists both (06 in the PR #7110 feedback).
func TestReadAIFFAndCAF(t *testing.T) {
	want := pcmLE()
	for _, tc := range []struct {
		name string
		read func([]byte) ([]byte, int, int, error)
		file []byte
		near bool // float rounding
	}{
		{"AIFF", ReadAIFF, aiff("AIFF", "", 16, samples(16, true, false)), false},
		{"AIFF 24-bit", ReadAIFF, aiff("AIFF", "", 24, samples(24, true, false)), false},
		{"AIFF-C sowt", ReadAIFF, aiff("AIFC", "sowt", 16, samples(16, false, false)), false},
		{"AIFF-C fl32", ReadAIFF, aiff("AIFC", "fl32", 32, samples(32, true, true)), true},
		{"CAF", ReadCAF, caf("lpcm", 0, 16, samples(16, true, false)), false},
		{"CAF float, little-endian", ReadCAF, caf("lpcm", 3, 32, samples(32, false, true)), true},
	} {
		pcm, rate, ch, err := tc.read(tc.file)
		if err != nil || rate != 16000 || ch != 1 || len(pcm) != len(want) {
			t.Errorf("%s: %d bytes at %d Hz, %d channels, %v", tc.name, len(pcm), rate, ch, err)
			continue
		}
		for i := range pcmSamples {
			got, w := int16(binary.LittleEndian.Uint16(pcm[2*i:])), pcmSamples[i]
			if got != w && !(tc.near && math.Abs(float64(got)-float64(w)) <= 2) {
				t.Errorf("%s: sample %d is %d, want %d", tc.name, i, got, w)
			}
		}
	}
	if _, _, _, err := ReadCAF(caf("aac ", 0, 0, nil)); err == nil || !strings.Contains(err.Error(), "compressed") {
		t.Errorf("AAC in CAF: %v", err)
	}
	if _, _, _, err := ReadAIFF(aiff("AIFC", "ima4", 16, nil)); err == nil || !strings.Contains(err.Error(), "compressed") {
		t.Errorf("IMA in AIFF-C: %v", err)
	}
}
