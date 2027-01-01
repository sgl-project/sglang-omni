// Package winsound plays decoded sound on Windows's default output
// (winmm's waveOut): each sound opens the device on its own, so sounds
// that overlap are mixed by Windows rather than cut off. Off Windows Play
// fails (ErrUnsupported). It knows nothing of the catalogue: the app
// decodes the files and hands it samples.
package winsound

import (
	"errors"
	"math"
)

// ErrUnsupported: Play off Windows.
var ErrUnsupported = errors.New("winsound: no sound output on this system")

// ErrNoDevice: Windows has no sound output (no device, or no driver).
var ErrNoDevice = errors.New("winsound: no sound output device")

// ErrEmpty: a sound with no samples, or channels of different lengths.
var ErrEmpty = errors.New("winsound: the sound has no samples")

// interleave is left and right (−1…1) at volume (0–1) as 16-bit stereo
// PCM, little-endian, left first: what waveOut plays.
func interleave(left, right []float32, volume float64) ([]byte, error) {
	if len(left) == 0 || len(left) != len(right) {
		return nil, ErrEmpty
	}
	gain := min(1, max(0, volume))
	if math.IsNaN(gain) {
		gain = 0
	}
	out := make([]byte, 4*len(left))
	for i := range left {
		for c, sample := range [2]float32{left[i], right[i]} {
			x := float64(sample)
			if math.IsNaN(x) {
				x = 0
			}
			v := int16(math.Round(min(1, max(-1, x)) * gain * math.MaxInt16))
			out[4*i+2*c] = byte(v)
			out[4*i+2*c+1] = byte(uint16(v) >> 8)
		}
	}
	return out, nil
}
