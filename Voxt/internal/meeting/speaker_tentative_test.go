package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// frames of 80 ms: sure frames for slot, or unsure ones (no voice above 0.7).
func feed(v *acousticSpeakers, at *time.Duration, slot int, d time.Duration, sure bool) {
	for end := *at + d; *at < end; *at += 80 * time.Millisecond {
		scores := [8]float32{}
		if sure {
			scores[slot] = 0.95
		} else {
			scores[slot], scores[(slot+1)%8] = 0.6, 0.3
		}
		v.add([]speaker.Frame{{Start: *at, End: *at + 80*time.Millisecond, Scores: scores}})
	}
}

// At a meeting's start the model is unsure of much of a voice's first line;
// what it is sure of decides, so that line gets the voice's number.
func TestUnsureFramesDoNotHideAVoice(t *testing.T) {
	var v acousticSpeakers
	at := time.Duration(0)
	feed(&v, &at, 2, 2*time.Second, false) // the first line: 40% unsure,
	feed(&v, &at, 2, 3*time.Second, true)  // then 60% sure
	line := [2]time.Duration{0, at}
	feed(&v, &at, 2, time.Second, true)
	if v.slots[2] != "s1" {
		t.Fatalf("numbers %v", v.slots)
	}
	if id := v.slots[v.slotForRange(line[0], line[1])]; id != "s1" {
		t.Fatalf("first line: %q", id)
	}
	// Two voices sure in one line (a line across two people): no number.
	start := at
	feed(&v, &at, 2, 2*time.Second, true)
	feed(&v, &at, 5, 2*time.Second, true)
	if id := v.slots[v.slotForRange(start, at)]; id != "" {
		t.Fatalf("a line across two voices: %q", id)
	}
}
