package reveal

import (
	"testing"
	"time"
)

// TestRevealRunes: the shown text moves on at a steady pace, faster the
// more is left but never past revealMax, and at once to a shorter draft.
func TestRevealRunes(t *testing.T) {
	for _, c := range []struct {
		shown, total int
		dt           time.Duration
		want         int
	}{
		{0, 0, time.Second, 0},
		{0, 5, 33 * time.Millisecond, 1},       // a few left: revealMin, at least one
		{0, 10, time.Second, 10},               // never past the draft
		{0, 100, time.Second, 100},             // what is left, over revealCatchUp
		{0, 4000, time.Second, int(revealMax)}, // a burst: no faster than revealMax
		{100, 4000, 100 * time.Millisecond, 116},
		{50, 20, 33 * time.Millisecond, 20}, // the draft got shorter
	} {
		if got := Runes(c.shown, c.total, c.dt, true); got != c.want {
			t.Errorf("Runes(%d, %d, %v) = %d, want %d", c.shown, c.total, c.dt, got, c.want)
		}
	}
	// The model ended: no slower than revealMax, no cap on a long rest.
	if few, many := Runes(0, 50, 100*time.Millisecond, false), Runes(0, 4000, 100*time.Millisecond, false); few != 16 || many != 800 {
		t.Errorf("ended: %d of 50, %d of 4000 after 100 ms", few, many)
	}
}
