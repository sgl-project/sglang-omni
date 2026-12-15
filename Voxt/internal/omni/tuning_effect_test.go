package omni

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// piecesWith sends pcm to a stream of a opened with req and returns the
// samples of each piece recognised while it recorded (the rest left out).
func piecesWith(t *testing.T, f *fake, a *ASR, req asr.StreamRequest, pcm []byte, want bool) []int {
	t.Helper()
	req.SampleRate = sampleRate
	st, err := a.Open(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	sendAll(t, st, pcm)
	if want {
		f.waitLogged(t, "piece 1 of the recording")
	} else {
		lookedAtAll(t, st)
	}
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	drain(t, st)
	var out []int
	finals := f.records("final")
	for _, r := range finals[:len(finals)-1] {
		out = append(out, r.Samples)
	}
	return out
}

// TestPieceTuningTakesEffect: each Speech pieces row changes where the
// recording is cut, against the model's own policy on the same audio.
func TestPieceTuningTakesEffect(t *testing.T) {
	pcm := speechAndPauses(5) // 8.5 s; piecesASR: pieces from 2 s, 1–3 s long, pauses of 150 ms
	for _, c := range []struct {
		name   string
		tuning asr.PieceTuning
		pieces bool
		check  func(t *testing.T, pieces []int)
	}{
		{name: "model's own", pieces: true},
		{name: "pieces from past the recording", tuning: asr.PieceTuning{After: 30 * time.Second}},
		{name: "shortest piece", tuning: asr.PieceTuning{Min: 2500 * time.Millisecond, Max: 4 * time.Second}, pieces: true, check: func(t *testing.T, pieces []int) {
			for i, n := range pieces {
				if n < samplesOf(2500*time.Millisecond) {
					t.Errorf("piece %d is %d samples, shorter than the shortest piece", i+1, n)
				}
			}
		}},
		// No pause is long enough: the model's longest piece (3 s) cuts at
		// the quietest moment; a longest piece past the recording cuts nowhere.
		{name: "pause longer than any", tuning: asr.PieceTuning{PauseMin: 2 * time.Second}, pieces: true},
		{name: "longest piece", tuning: asr.PieceTuning{PauseMin: 2 * time.Second, Max: 10 * time.Second}},
		// With a longest piece past the recording, only a pause cuts.
		{name: "longest piece, pauses", tuning: asr.PieceTuning{Max: 10 * time.Second}, pieces: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
			got := piecesWith(t, f, piecesASR(t, f), asr.StreamRequest{PieceTuning: c.tuning}, pcm, c.pieces)
			if (len(got) > 0) != c.pieces {
				t.Fatalf("%d pieces while recording, want pieces %t", len(got), c.pieces)
			}
			if c.check != nil {
				c.check(t, got)
			}
		})
	}
}

// TestEarlyPieceTuningTakesEffect: with clean-up as you speak, the Early*
// rows replace earlyPieces (from 20 s, 10–25 s long) on a model whose own
// pieces start later.
func TestEarlyPieceTuningTakesEffect(t *testing.T) {
	pcm := speechAndPauses(12) // 20.4 s
	for _, c := range []struct {
		name     string
		tuning   asr.PieceTuning
		pieces   bool
		min, max time.Duration // the first piece's length
	}{
		{name: "early pieces' own", pieces: true, min: 10 * time.Second, max: 21 * time.Second},
		{name: "pieces from", tuning: asr.PieceTuning{EarlyAfter: 30 * time.Second}},
		{name: "shortest and longest piece", tuning: asr.PieceTuning{EarlyMin: 5 * time.Second, EarlyMax: 8 * time.Second}, pieces: true, min: 5 * time.Second, max: 8 * time.Second},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
			a := piecesASR(t, f)
			a.spec.ASR.PiecesAfter, a.spec.ASR.PieceMin, a.spec.ASR.PieceSeconds, a.spec.ASR.PieceMax = 60*time.Second, 10*time.Second, 15*time.Second, 25*time.Second
			got := piecesWith(t, f, a, asr.StreamRequest{EarlyPieces: true, PieceTuning: c.tuning}, pcm, c.pieces)
			if (len(got) > 0) != c.pieces {
				t.Fatalf("%d pieces while recording, want pieces %t", len(got), c.pieces)
			}
			if c.pieces && (got[0] < samplesOf(c.min) || got[0] > samplesOf(c.max)) {
				t.Errorf("the first piece is %v, want %v to %v", time.Duration(got[0])*time.Second/sampleRate, c.min, c.max)
			}
		})
	}
}

// TestPiecesForMeetings: the policy a meeting's final pass cuts with is the
// model's, with the user's Speech pieces rows applied as a stream's are.
func TestPiecesForMeetings(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
	a := piecesASR(t, f)
	spec := a.Spec().ASR
	got, ok := a.Pieces(asr.PieceTuning{})
	if want := (asr.Pieces{Min: spec.PieceMin, Max: spec.PieceMax, PauseMin: spec.PauseMin, Window: spec.CutWindow}); !ok || got != want {
		t.Fatalf("model's own: %+v %t, want %+v", got, ok, want)
	}
	got, _ = a.Pieces(asr.PieceTuning{Min: 1500 * time.Millisecond, Max: 2500 * time.Millisecond, PauseMin: 400 * time.Millisecond})
	if want := (asr.Pieces{Min: 1500 * time.Millisecond, Max: 2500 * time.Millisecond, PauseMin: 400 * time.Millisecond, Window: spec.CutWindow}); got != want {
		t.Errorf("tuned: %+v, want %+v", got, want)
	}
}
