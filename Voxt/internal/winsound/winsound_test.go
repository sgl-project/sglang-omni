package winsound

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// TestInterleave: samples become 16-bit stereo, left first, scaled by the
// volume and clamped; a sound with no samples or uneven channels fails.
func TestInterleave(t *testing.T) {
	got, err := interleave([]float32{1, -1, 0.5, 2}, []float32{0, 0.25, -2, float32(math.NaN())}, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []int16{32767, 0, -32767, 8192, 16384, -32767, 32767, 0}
	for i, w := range want {
		if v := int16(binary.LittleEndian.Uint16(got[2*i:])); v != w {
			t.Errorf("sample %d: %d, want %d", i, v, w)
		}
	}
	half, _ := interleave([]float32{1}, []float32{-1}, 0.5)
	if l, r := int16(binary.LittleEndian.Uint16(half)), int16(binary.LittleEndian.Uint16(half[2:])); l != 16384 || r != -16384 {
		t.Errorf("half volume: %d, %d", l, r)
	}
	for _, volume := range []float64{-1, math.NaN()} {
		quiet, _ := interleave([]float32{1}, []float32{1}, volume)
		if binary.LittleEndian.Uint32(quiet) != 0 {
			t.Errorf("volume %v: % x", volume, quiet)
		}
	}
	for _, c := range [][2][]float32{{nil, nil}, {{1, 2}, {1}}} {
		if _, err := interleave(c[0], c[1], 1); !errors.Is(err, ErrEmpty) {
			t.Errorf("%v: %v, want ErrEmpty", c, err)
		}
	}
}
