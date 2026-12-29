package omni

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// TestTunedPieces: the user's pieces replace the model's; zero keeps the
// model's value, a range upside down keeps the model's range, and the
// model itself is not changed.
func TestTunedPieces(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, nil)
	a := f.asr(t, ASRAccurate)
	own := *a.spec.ASR
	if a.tuned(asr.PieceTuning{}) != a {
		t.Fatal("no tuning made a copy")
	}
	c := a.tuned(asr.PieceTuning{After: 30 * time.Second, Min: 10 * time.Second, Max: 20 * time.Second, PauseMin: 500 * time.Millisecond})
	if got := c.spec.ASR; got.PiecesAfter != 30*time.Second || got.PieceMin != 10*time.Second || got.PieceMax != 20*time.Second || got.PauseMin != 500*time.Millisecond {
		t.Errorf("tuned: %+v", *got)
	}
	if m := a.spec.ASR; m.PiecesAfter != own.PiecesAfter || m.PieceMin != own.PieceMin || m.PieceMax != own.PieceMax || m.PauseMin != own.PauseMin {
		t.Errorf("the model changed: %+v, was %+v", *m, own)
	}
	c = a.tuned(asr.PieceTuning{Min: 50 * time.Second, Max: 30 * time.Second})
	if got := c.spec.ASR; got.PieceMin != own.PieceMin || got.PieceMax != own.PieceMax || got.PiecesAfter != own.PiecesAfter {
		t.Errorf("upside down: %+v, want the model's %+v", *got, own)
	}
}

// TestEarlyForTuning: the early pieces take the user's Early* fields, and
// keep their own range when the user's is upside down.
func TestEarlyForTuning(t *testing.T) {
	if got := earlyFor(asr.PieceTuning{}); got != earlyPieces {
		t.Errorf("untuned: %+v", got)
	}
	got := earlyFor(asr.PieceTuning{EarlyAfter: 12 * time.Second, EarlyMin: 6 * time.Second, EarlyMax: 14 * time.Second})
	if got.After != 12*time.Second || got.Min != 6*time.Second || got.Max != 14*time.Second || got.Target != earlyPieces.Target {
		t.Errorf("tuned: %+v", got)
	}
	got = earlyFor(asr.PieceTuning{EarlyMin: 30 * time.Second})
	if got.Min != earlyPieces.Min || got.Max != earlyPieces.Max {
		t.Errorf("upside down: %+v", got)
	}
}
