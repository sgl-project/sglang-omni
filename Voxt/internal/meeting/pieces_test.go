package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// TestPlanPiecesAsDictation: with the model's pieces (20 to 45 s, pauses
// of 300 ms), a track of 9.5 s utterances 0.5 s apart is cut only in those
// pauses, each piece 20 to 45 s long; a minute of silence is left out.
func TestPlanPiecesAsDictation(t *testing.T) {
	s := func(d time.Duration) int { return int(int64(d) * asr.SampleRate / int64(time.Second)) }
	var speech []vad.Segment
	at := 0
	for i := range 20 {
		if i == 10 {
			at += s(time.Minute)
		}
		speech = append(speech, vad.Segment{Start: at, End: at + s(9500*time.Millisecond)})
		at += s(10 * time.Second)
	}
	p := DefaultChunkParams()
	p.Pad = 0
	chunks := planPieces(speech, at, asr.Pieces{Min: 20 * time.Second, Max: 45 * time.Second, PauseMin: 300 * time.Millisecond}, p)
	if len(chunks) < 4 {
		t.Fatalf("%d pieces: %+v", len(chunks), chunks)
	}
	silence := vad.Segment{Start: speech[9].End, End: speech[10].Start}
	for i, c := range chunks {
		n := c.End - c.Start
		last := i == len(chunks)-1 || chunks[i+1].Start >= silence.End && c.End <= silence.Start
		if n > s(45*time.Second) || n < s(20*time.Second) && !last {
			t.Errorf("piece %d is %v", i, time.Duration(n)*time.Second/asr.SampleRate)
		}
		if mid := (silence.Start + silence.End) / 2; c.Start < mid && c.End > mid {
			t.Errorf("piece %d covers the silence: %+v", i, c)
		}
		inPause := false
		for k := 0; k+1 < len(speech); k++ {
			if c.End >= speech[k].End && c.End <= speech[k+1].Start {
				inPause = true
			}
		}
		// Pad 0 is the default 120 ms: the last piece ends just after the speech.
		if c.End < speech[len(speech)-1].End && !inPause {
			t.Errorf("piece %d ends inside speech at %d", i, c.End)
		}
	}
	// Without pieces the meeting's own plan sends 60 s chunks.
	if own := PlanChunks(speech, at, p); len(own) >= len(chunks) {
		t.Errorf("the meeting's own plan has %d chunks, the pieces %d", len(own), len(chunks))
	}
}
