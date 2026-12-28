package dsp

import (
	"bytes"
	"math"
	"testing"
)

func TestSuppressEcho(t *testing.T) {
	// Use different parts of a recording for the speakers and microphone.
	// The playback arrives 17.3 ms later through a quieter path with a
	// second, weaker reflection. Its delay is not a whole millisecond.
	speech := loadSample(t)
	const lookback = 1024
	n := sec(.1)
	offset := lookback - 277
	loudest := func(s []float64) []float64 {
		best := s[:lookback+n]
		for len(s) >= len(best) {
			if x := s[:len(best)]; rmsDB(x) > rmsDB(best) {
				best = x
			}
			s = s[n:]
		}
		return scaleTo(best, -20)
	}
	play := loudest(speech[:len(speech)/2])
	near := scaleTo(loudest(speech[len(speech)/2:])[lookback:], -27)
	echo := add(gainOf(play[offset:offset+n], -7), gainOf(play[offset-21:offset+n-21], -24))
	ref := toPCM(play)
	got := toFloat(SuppressEcho(toPCM(echo), ref))
	if drop := rmsDB(echo) - rmsDB(got); drop < 13 {
		t.Fatalf("echo fell by only %.1f dB", drop)
	}
	// Headphones: unrelated speech should be bit-exact.
	local := toPCM(near)
	if !bytes.Equal(SuppressEcho(local, ref), local) {
		t.Fatal("changed unrelated speech")
	}
	if !bytes.Equal(SuppressEcho(local, nil), local) {
		t.Fatal("changed speech without playback")
	}
	// Double talk should move toward the local speaker without adding
	// sound where the mic was silent or increasing any sample.
	mixed := toPCM(add(echo, near))
	before := toFloat(mixed)
	after := toFloat(SuppressEcho(mixed, ref))
	var initial, residual float64
	for i, v := range after {
		if math.Abs(v) > math.Abs(before[i]) || v*before[i] < 0 {
			t.Fatalf("added sound at sample %d", i)
		}
		initial += math.Pow(before[i]-near[i], 2)
		residual += math.Pow(v-near[i], 2)
	}
	if residual >= .65*initial {
		t.Fatalf("double-talk error %g, before %g", residual, initial)
	}
}
