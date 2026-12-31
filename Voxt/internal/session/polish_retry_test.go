package session

import (
	"errors"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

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
