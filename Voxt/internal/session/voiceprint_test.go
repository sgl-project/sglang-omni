package session

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type testVoiceprintVerifier struct {
	matched bool
	score   float64
	err     error
	calls   int
}

func (v *testVoiceprintVerifier) Verify(_ context.Context, _ []byte) (bool, float64, error) {
	v.calls++
	return v.matched, v.score, v.err
}

func TestVoiceprintRejectsNonOwnerAndAllowsOwner(t *testing.T) {
	t.Run("rejected", func(t *testing.T) {
		vp := &testVoiceprintVerifier{matched: false, score: 0.21}
		h := newHarness(t, &fakeFile{text: "hello world"}, nil, func(c *Config, s *settings.Settings) {
			c.Voiceprint = vp
			s.Audio.Voiceprint.Enabled = true
			s.Features.Transcribe.Enhance = false
		})
		id := h.start()
		h.speak(id, 5)
		end := h.rec.wait(t)
		if vp.calls != 1 {
			t.Fatalf("voiceprint calls = %d, want 1", vp.calls)
		}
		if end.State != Cancelled || end.Problem == nil || end.Problem.Code != ProblemVoiceprintRejected {
			t.Fatalf("end = %+v, want Cancelled with ProblemVoiceprintRejected", end)
		}
		if end.Result != "" || len(h.text.pasted) != 0 || len(h.hist.entries) != 0 {
			t.Fatalf("rejected recording leaked output: result=%q pasted=%d hist=%d", end.Result, len(h.text.pasted), len(h.hist.entries))
		}
	})

	t.Run("matched", func(t *testing.T) {
		vp := &testVoiceprintVerifier{matched: true, score: 0.82}
		h := newHarness(t, &fakeFile{text: "hello world"}, nil, func(c *Config, s *settings.Settings) {
			c.Voiceprint = vp
			s.Audio.Voiceprint.Enabled = true
			s.Features.Transcribe.Enhance = false
		})
		id := h.start()
		h.speak(id, 5)
		end := h.rec.wait(t)
		if vp.calls != 1 {
			t.Fatalf("voiceprint calls = %d, want 1", vp.calls)
		}
		if end.State != Done || end.Result != "hello world" || len(h.text.pasted) != 1 {
			t.Fatalf("end = %+v, pasted=%d, want Done with inserted result", end, len(h.text.pasted))
		}
	})
}
