package dsp

import (
	"encoding/binary"
	"math"
	"slices"
)

// SuppressEcho estimates a delayed copy of playback in a 16 kHz mic frame.
// Playback includes the lookback before the frame and ends at its last
// sample. The caller owns both inputs. No system samples are mixed into
// the output: the mask can only reduce each mic sample toward zero.
func SuppressEcho(mic, playback []byte) []byte {
	// Avoid fitting a delay to a short tail or to a lone transient.
	const minSamples = 640 // 40 ms
	if len(mic) < 2*minSamples || len(playback) < len(mic) {
		return mic
	}
	samples := func(p []byte) []float64 {
		s := make([]float64, len(p)/2)
		for i := range s {
			s[i] = float64(int16(binary.LittleEndian.Uint16(p[2*i:])))
		}
		return s
	}
	near, far := samples(mic), samples(playback)
	// Search every possible delay, using every fourth sample for the
	// estimate only. Then confirm the match over the complete frame.
	best, offset := 0.0, 0
	for i := 0; i+len(near) <= len(far); i++ {
		score, _ := echoFit(near, far[i:], 4)
		if score > best {
			best, offset = score, i
		}
	}
	const match = 0.36 // absolute correlation at least 0.6
	if best < match {
		return mic
	}
	far = far[offset : offset+len(near)]
	score, gain := echoFit(near, far, 1)
	if score < match {
		return mic
	}

	out := slices.Clone(mic)
	// Recheck every 10 ms. A strong echo in one part of the frame
	// must not suppress unrelated speech in another.
	const block = 160
	for i := 0; i < len(near); i += block {
		end := min(i+block, len(near))
		local, g := echoFit(near[i:end], far[i:end], 1)
		if local < .25 || g*gain <= 0 {
			continue
		}
		for j := i; j < end; j++ {
			m, e := near[j], gain*far[j]
			if m*e > 0 {
				v, _ := toInt16(m - math.Copysign(min(math.Abs(e), math.Abs(m)), m))
				binary.LittleEndian.PutUint16(out[2*j:], uint16(v))
			}
		}
	}
	return out
}

// echoFit returns squared normalized correlation and the least-squares
// gain from playback to the microphone. Remove DC from the fit.
func echoFit(near, far []float64, step int) (float64, float64) {
	var xy, xx, yy, sx, sy float64
	for j := 0; j < len(near); j += step {
		x, y := far[j], near[j]
		xy += x * y
		xx += x * x
		yy += y * y
		sx += x
		sy += y
	}
	n := float64((len(near) + step - 1) / step)
	xy -= sx * sy / n
	xx -= sx * sx / n
	yy -= sy * sy / n
	if xx < 64*n || yy < 64*n { // under 8 PCM units RMS
		return 0, 0
	}
	return xy * xy / (xx * yy), xy / xx
}
