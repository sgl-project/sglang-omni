package session

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestWriteCancel cancels Translate while it reads the selection and
// while the answer streams: nothing is pasted or kept.
func TestWriteCancel(t *testing.T) {
	t.Run("reading", func(t *testing.T) {
		sel := &fakeSelector{text: "x", delay: time.Second}
		h := newHarness(t, &fakeFile{text: "x"}, &fakeLLM{text: "y"}, func(c *Config, _ *settings.Settings) { c.Select = sel })
		id, _ := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack})
		h.rec.waitFor(t, "reading", func(s Snapshot) bool { return s.State == Reading })
		h.m.Cancel(id)
		if end := h.rec.wait(t); end.State != Cancelled || h.audio.recorded() != 0 || len(h.hist.all()) != 0 {
			t.Errorf("end %+v", end)
		}
	})
	t.Run("streaming", func(t *testing.T) {
		sel := &fakeSelector{text: "x"}
		h := newHarness(t, &fakeFile{text: "x"}, &fakeLLM{hang: true}, func(c *Config, _ *settings.Settings) { c.Select = sel })
		id, _ := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack})
		h.rec.waitFor(t, "a draft", func(s Snapshot) bool { return s.Draft != "" })
		h.m.Cancel(id)
		// The translation of a selection streams into the card (Replace).
		if end := h.rec.wait(t); end.State != Cancelled || len(h.text.pastes()) != 0 || len(h.hist.all()) != 0 || end.Result != "" {
			t.Errorf("end %+v", end)
		}
	})
	t.Run("the answer times out", func(t *testing.T) {
		sel := &fakeSelector{text: "x"}
		h := newHarness(t, &fakeFile{text: "x"}, &fakeLLM{hang: true}, func(c *Config, _ *settings.Settings) {
			c.Select = sel
			c.LLMBase, c.WriteTimeout = 50*time.Millisecond, 50*time.Millisecond
		})
		h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack})
		end := h.rec.wait(t)
		if end.State != Failed || end.Problem.Code != ProblemLLM || !end.Card || !errors.Is(end.Problem.Err, context.DeadlineExceeded) {
			t.Errorf("end %+v %v", end, end.Problem)
		}
	})
}
