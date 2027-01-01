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

type testVoiceprintFilter struct {
	out   VoiceprintOutcome
	err   error
	calls int
}

func (f *testVoiceprintFilter) Verify(_ context.Context, _ []byte) (bool, float64, error) {
	return f.out.Matched, f.out.Score, f.err
}

func (f *testVoiceprintFilter) FilterOwner(_ context.Context, _ []byte) (VoiceprintOutcome, error) {
	f.calls++
	return f.out, f.err
}

func TestVoiceprintFilterTranscribesOnlyOwnerPCM(t *testing.T) {
	// Filtered PCM is a distinct 2-second speech buffer (non-zero amplitude so VAD keeps it).
	filtered := make([]byte, 2*16000*2)
	for i := 0; i < len(filtered); i += 2 {
		v := int16(4000)
		filtered[i] = byte(v)
		filtered[i+1] = byte(v >> 8)
	}
	ft := &fakeFile{text: "owner only sentence"}
	vp := &testVoiceprintFilter{
		out: VoiceprintOutcome{
			Matched:         true,
			Filtered:        true,
			PCM:             filtered,
			Score:           0.76,
			BestScore:       0.79,
			MinScore:        0.18,
			KeptSegments:    2,
			DroppedSegments: 1,
		},
	}
	h := newHarness(t, ft, nil, func(c *Config, s *settings.Settings) {
		c.Voiceprint = vp
		s.Audio.Voiceprint.Enabled = true
		s.Features.Transcribe.Enhance = false
		s.Audio.VAD.Off = true
	})
	id := h.start()
	h.speak(id, 40) // 4 seconds raw audio (owner + non-owner)
	end := h.rec.wait(t)
	if vp.calls != 1 {
		t.Fatalf("filter calls = %d, want 1", vp.calls)
	}
	if end.State != Done || end.Result != "owner only sentence" {
		t.Fatalf("end = %+v, want Done with owner only sentence", end)
	}
	if ft.bytes != len(filtered) {
		t.Fatalf("ASR received %d bytes, want filtered %d bytes", ft.bytes, len(filtered))
	}
}
