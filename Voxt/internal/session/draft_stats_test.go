package session

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestFinalDraftStatsReachSnapshot(t *testing.T) {
	want := &asr.DraftStats{VerifyRounds: 3, Proposed: 12, Accepted: 8}
	h := newHarness(t, &fakeStreamer{final: "hello", draft: want}, nil, nil)
	id := h.start()
	h.speak(id, 5)
	h.rec.wait(t)
	got := h.m.Current().DraftStats
	if got == nil || *got != *want {
		t.Fatalf("draft stats = %+v, want %+v", got, want)
	}
}
