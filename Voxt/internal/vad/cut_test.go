package vad

import (
	"encoding/binary"
	"testing"
)

// TestPieceEnd: a pause between lo and hi is the cut; without one the
// quietest window once the audio reaches hi, and nothing before.
func TestPieceEnd(t *testing.T) {
	pcm := make([]byte, 2000)
	for i := range 1000 {
		v := int16(8000)
		if i >= 700 && i < 710 {
			v = 10
		}
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(v))
	}
	all := []Segment{{Start: 0, End: 800}}
	for _, c := range []struct {
		name   string
		pcm    []byte
		speech []Segment
		at     int
		ok     bool
	}{
		{"pause", pcm, []Segment{{Start: 0, End: 300}, {Start: 400, End: 800}}, 550, true},
		{"no pause: the quietest", pcm, all, 705, true},
		{"no pause yet", pcm[:1500], all[:1], 0, false},
		{"shorter than lo", pcm[:400], nil, 0, false},
	} {
		at, ok := PieceEnd(c.pcm, c.speech, 200, 1000, 50, 10)
		if at != c.at || ok != c.ok {
			t.Errorf("%s: %d %v, want %d %v", c.name, at, ok, c.at, c.ok)
		}
	}
}
