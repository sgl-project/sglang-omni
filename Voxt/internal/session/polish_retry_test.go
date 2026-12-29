package session

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestDegradedTranscribeCanRetryPolish reproduces a polish failure after the
// recognised text was delivered: the answer card must offer a polish-only retry.
func TestDegradedTranscribeCanRetryPolish(t *testing.T) {
	model := &fakeLLM{err: errors.New("503"), failOn: 1}
	h := newHarness(t, &fakeFile{text: "um hello aura link"}, model, func(c *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = true
		c.ResolveLLM = func(context.Context, Kind, settings.Settings) LLMReadiness {
			return LLMReadiness{LLM: model}
		}
		c.LLMBase, c.LLMTimeout = 50*time.Millisecond, 100*time.Millisecond
	})
	id := h.start()
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.Result == "" || end.Problem == nil || end.Problem.Code != ProblemLLM || !end.Problem.Degraded {
		t.Fatalf("not a delivered degraded result: %+v", end)
	}
	if !end.CanRetryPolish() {
		t.Fatalf("degraded Transcribe result has no polish retry: %+v", end)
	}
}

func TestCanRetryPolishStates(t *testing.T) {
	degraded := func() Snapshot {
		return Snapshot{Kind: store.KindTranscribe, State: Done, Spoken: "um hello",
			Problem: &Problem{Code: ProblemLLM, Err: errors.New("503"), Degraded: true}}
	}
	if !degraded().CanRetryPolish() {
		t.Fatal("a degraded Transcribe result needs a polish retry")
	}
	for name, change := range map[string]func(*Snapshot){
		"live":             func(s *Snapshot) { s.State = Composing },
		"failed":           func(s *Snapshot) { s.State = Failed },
		"not degraded":     func(s *Snapshot) { s.Problem.Degraded = false },
		"another problem":  func(s *Snapshot) { s.Problem.Code = ProblemASR },
		"no problem":       func(s *Snapshot) { s.Problem = nil },
		"no spoken text":   func(s *Snapshot) { s.Spoken = " \n" },
		"translate result": func(s *Snapshot) { s.Kind = store.KindTranslate },
		"rewrite result":   func(s *Snapshot) { s.Kind = store.KindRewrite },
	} {
		t.Run(name, func(t *testing.T) {
			s := degraded()
			change(&s)
			if s.CanRetryPolish() {
				t.Errorf("unexpected polish retry: %+v", s)
			}
		})
	}
}

func TestPolishRetryUsesSpokenTextWithoutNewDelivery(t *testing.T) {
	for _, keepHistory := range []bool{true, false} {
		t.Run(map[bool]string{true: "history on", false: "history off"}[keepHistory], func(t *testing.T) {
			model := &fakeLLM{text: "Polished.", err: errors.New("503"), failOn: 1}
			provider := &fakeFile{text: "um hello aura link"}
			h := newHarness(t, provider, model, func(c *Config, s *settings.Settings) {
				s.Features.Transcribe.Enhance = true
				s.Privacy.KeepHistory = keepHistory
				c.ResolveLLM = func(context.Context, Kind, settings.Settings) LLMReadiness {
					return LLMReadiness{LLM: model}
				}
				c.LLMBase, c.LLMTimeout = 50*time.Millisecond, 100*time.Millisecond
			})
			id := h.start()
			h.speak(id, 5)
			end := h.rec.wait(t)
			if !end.CanRetryPolish() {
				t.Fatalf("no retry for %+v", end)
			}
			before := h.m.Current()
			polished, err := h.m.Polish(t.Context(), end.Spoken)
			if err != nil || polished != "Polished." {
				t.Fatalf("polish: %q, %v", polished, err)
			}
			requests := model.requests()
			if len(requests) != 2 {
				t.Fatalf("%d LLM requests, want the failed one and the retry", len(requests))
			}
			last := requests[1].Messages[len(requests[1].Messages)-1].Content
			if !strings.Contains(last, end.Spoken) || !strings.Contains(last, "VoxtNew") {
				t.Errorf("retry did not use Spoken: %q", last)
			}
			if provider.calls != 1 || len(h.text.pastes()) != 1 || h.text.pastes()[0] != end.Result {
				t.Errorf("retry recognised or pasted again: ASR=%d pastes=%q", provider.calls, h.text.pastes())
			}
			if after := h.m.Current(); after.ID != before.ID || after.Rev != before.Rev {
				t.Errorf("private polish changed the session: before %+v after %+v", before, after)
			}
			entries := h.hist.all()
			if keepHistory {
				if len(entries) != 1 || entries[0].ID != id || entries[0].RawText != end.Raw || entries[0].Result != end.Result {
					t.Errorf("private polish changed history: %+v", entries)
				}
			} else if len(entries) != 0 {
				t.Errorf("history disabled but polish kept entries: %+v", entries)
			}
		})
	}
}
