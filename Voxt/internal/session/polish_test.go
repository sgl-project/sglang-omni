package session

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestPolish: a request of SGLive gets Transcribe's clean-up, also with that off for
// dictations, beside a session, and nobody else sees it.
func TestPolish(t *testing.T) {
	model := &fakeLLM{text: "Open GLM."}
	h := newHarness(t, &fakeFile{}, nil, func(cfg *Config, s *settings.Settings) {
		s.Privacy.LogText, s.Features.Transcribe.Enhance = true, false
		cfg.ResolveLLM = func(_ context.Context, _ Kind, s settings.Settings) LLMReadiness {
			if !s.Features.Transcribe.Enhance {
				return LLMReadiness{Outcome: LLMNotRequested}
			}
			return LLMReadiness{LLM: model, Outcome: LLMAvailable}
		}
	})
	text, err := h.m.Polish(t.Context(), "um open uh gom")
	if err != nil || text != "Open GLM." {
		t.Fatalf("got %q, %v", text, err)
	}
	sent := model.requests()
	if len(sent) != 1 || !strings.Contains(sent[0].Messages[len(sent[0].Messages)-1].Content, "um open uh gom") {
		t.Errorf("the model was asked %+v", sent)
	}
	if h.hist.all() != nil || len(h.rec.all()) > 0 || h.m.Current().State != Idle {
		t.Errorf("history %+v, snapshots %+v", h.hist.all(), h.rec.all())
	}
	if logs := strings.Join(h.logs, "\n"); strings.Contains(logs, "gom") || strings.Contains(logs, "GLM") {
		t.Errorf("the log has the words: %s", logs)
	}
}

// TestPolishSnippets: a trigger in a request is its snippet, as in a dictation, and stays
// out of the log.
func TestPolishSnippets(t *testing.T) {
	model := &fakeLLM{text: "Send it to my email address, please."}
	h := newHarness(t, &fakeFile{}, nil, func(cfg *Config, s *settings.Settings) {
		withSnippets(cfg, s)
		s.Privacy.LogText = true
		cfg.ResolveLLM = func(context.Context, Kind, settings.Settings) LLMReadiness { return LLMReadiness{LLM: model} }
	})
	for said, want := range map[string]string{
		"send it to my email address please": "Send it to ruiling@example.com, please.",
		"My email address.":                  "ruiling@example.com",
	} {
		if text, err := h.m.Polish(t.Context(), said); err != nil || text != want {
			t.Errorf("%q: got %q, %v", said, text, err)
		}
	}
	if len(model.requests()) != 1 || h.logged("ruiling") {
		t.Errorf("%d requests, logs %q", len(model.requests()), h.logs)
	}
}

// TestPolishFailures: the next model takes over from one that fails, and without a
// model there is no text.
func TestPolishFailures(t *testing.T) {
	broken, second := &fakeLLM{err: errors.New("overloaded")}, &fakeLLM{text: "Open GLM."}
	ready := LLMReadiness{LLM: broken, Fallback: second}
	h := newHarness(t, &fakeFile{}, nil, func(cfg *Config, _ *settings.Settings) {
		cfg.ResolveLLM = func(context.Context, Kind, settings.Settings) LLMReadiness { return ready }
	})
	if text, err := h.m.Polish(t.Context(), "um open gom"); err != nil || text != "Open GLM." {
		t.Errorf("the second model: %q, %v", text, err)
	}
	ready.Fallback = nil
	if _, err := h.m.Polish(t.Context(), "um open gom"); err == nil {
		t.Error("a failure is no error")
	}
	ready.LLM = nil
	if _, err := h.m.Polish(t.Context(), "um open gom"); !errors.Is(err, ErrNoLLM) {
		t.Errorf("no model: %v", err)
	}
}

// A partial clean-up lost the spoken correction before SGLive typed it.
func TestPolishIncompleteRequest(t *testing.T) {
	ready := LLMReadiness{LLM: &fakeLLM{text: "Write LumaLab,", finish: llm.FinishLength}}
	manager := New(Config{ResolveLLM: func(context.Context, Kind, settings.Settings) LLMReadiness { return ready }})
	const words = "Write LumaLab, sorry, I mean LumaLive."
	if text, err := manager.Polish(t.Context(), words); err == nil {
		t.Errorf("accepted a truncated answer: %q", text)
	}
	ready.Fallback = &fakeLLM{text: "Write LumaLive."}
	if text, err := manager.Polish(t.Context(), words); err != nil || text != "Write LumaLive." {
		t.Errorf("fallback after truncation: %q, %v", text, err)
	}
	for _, remote := range []bool{false, true} {
		ready = LLMReadiness{LLM: &fakeLLM{texts: []string{"课程名是 LumaLab。", "<output> </output>"}}, LLMInfo: Model{Remote: remote}}
		if text, err := manager.Polish(t.Context(), "课程名是 LumaLab。 Sorry, I meant LumaLive."); err == nil {
			t.Errorf("remote=%t: accepted a request missing a part: %q", remote, text)
		}
	}
}

// TestPolishHidesErrors: a service can quote the words in its error, and none of them
// reach the log, whichever way the clean-up goes.
func TestPolishHidesErrors(t *testing.T) {
	const secret = "swordfish"
	quoting := &llm.Error{Code: llm.CodeBadRequest, Params: map[string]string{"detail": "cannot read: " + secret}}
	long := strings.Repeat("please open the "+secret+" file. ", 600)
	for _, test := range []struct {
		name, words string
		remote      bool
	}{
		{"one piece", "um open " + secret, false},
		{"pieces", long, false},
		{"pieces together", long, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{}, nil, func(cfg *Config, s *settings.Settings) {
				s.Privacy.LogText = false
				cfg.ResolveLLM = func(context.Context, Kind, settings.Settings) LLMReadiness {
					return LLMReadiness{
						LLM: &fakeLLM{err: quoting}, LLMInfo: Model{ID: "first", Remote: test.remote},
						Fallback: &fakeLLM{text: "Open it."}, FallbackInfo: Model{ID: "second"},
					}
				}
			})
			if _, err := h.m.Polish(t.Context(), test.words); err != nil {
				t.Fatalf("the second model: %v", err)
			}
			if h.logged(secret) || !h.logged("asking the fallback second") || !h.logged(llm.CodeBadRequest) {
				t.Errorf("logs %q", h.logs)
			}
			if pieces := h.logged("kept as recognised"); pieces != (test.words == long) {
				t.Errorf("in pieces: %t", pieces)
			}
		})
	}
}
