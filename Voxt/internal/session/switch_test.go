package session

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// waitRecorded waits for n input levels of the session recording.
func (h *harness) waitRecorded(n int) {
	h.t.Helper()
	h.rec.waitFor(h.t, "the recording", func(s Snapshot) bool { return s.State == Recording && s.LevelCount >= n })
}

func skills(reqs []llm.Request) []llm.Skill {
	var out []llm.Skill
	for _, r := range reqs {
		out = append(out, r.Skill)
	}
	return out
}

// TestSwitchWhileRecording: a session started by one feature's shortcut
// ends as the feature a Switch chose while it recorded. The recording is
// recognised once, the language model is asked once with the last
// feature's task, and the history keeps the last feature.
func TestSwitchWhileRecording(t *testing.T) {
	for _, tc := range []struct {
		name   string
		start  store.Kind
		to     []store.Kind
		skill  llm.Skill
		insert bool // the result goes in at the cursor (no card)
	}{
		{"dictate to translate", store.KindTranscribe, []store.Kind{store.KindTranslate}, llm.SkillTranslateText, true},
		{"dictate to ask", store.KindTranscribe, []store.Kind{store.KindRewrite}, llm.SkillRewrite, false},
		{"translate to dictate", store.KindTranslate, []store.Kind{store.KindTranscribe}, llm.SkillTranscribeEnhance, true},
		{"ask to dictate", store.KindRewrite, []store.Kind{store.KindTranscribe}, llm.SkillTranscribeEnhance, true},
		{"there and back", store.KindTranscribe, []store.Kind{store.KindTranslate, store.KindRewrite, store.KindTranscribe}, llm.SkillTranscribeEnhance, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			answer := "Done."
			if tc.skill == llm.SkillTranslateText {
				answer = "五点见。"
			}
			model := &fakeLLM{text: answer}
			asr := &fakeFile{text: "see you at five"}
			h := newHarness(t, asr, model, func(c *Config, s *settings.Settings) {
				s.Features.Transcribe.Enhance = true
				s.Features.Translate.ShowCard = false
			})
			id, err := h.m.Start(StartRequest{Kind: tc.start, Target: slack})
			if err != nil {
				t.Fatal(err)
			}
			h.waitRecorded(2)
			for _, kind := range tc.to {
				if !h.m.Switch(id, kind) {
					t.Fatalf("Switch to %s refused", kind)
				}
			}
			last := tc.to[len(tc.to)-1]
			h.rec.waitFor(t, "the switched kind", func(s Snapshot) bool { return s.Kind == last && s.State == Recording })
			h.speak(id, 4)
			end := h.rec.wait(t)
			if end.State != Done || end.Kind != last || end.StartKind != tc.start {
				t.Fatalf("end %s kind %s (started %s), want done %s (started %s): %+v", end.State, end.Kind, end.StartKind, last, tc.start, end.Problem)
			}
			if got := skills(model.requests()); len(got) != 1 || got[0] != tc.skill {
				t.Fatalf("language model asked %v, want once with %s", got, tc.skill)
			}
			if asr.calls != 1 {
				t.Errorf("recognised %d times, want once", asr.calls)
			}
			if pasted := h.text.pastes(); tc.insert != (len(pasted) == 1 && pasted[0] == answer) {
				t.Errorf("pasted %q, insert %t", pasted, tc.insert)
			}
			if !tc.insert && !end.Card {
				t.Errorf("the answer is neither inserted nor in the card")
			}
			entries := h.hist.all()
			if len(entries) != 1 || entries[0].Kind != last {
				t.Fatalf("history %+v, want one %s entry", entries, last)
			}
			if last == store.KindRewrite && entries[0].PromptText != "see you at five" {
				t.Errorf("Rewrite's entry keeps the instruction %q", entries[0].PromptText)
			}
		})
	}
}

// TestSwitchToAskReadsTheSelection: a dictation switched to Rewrite
// reads the selection of the app it started in, which the request then
// carries as its source; switched away from Rewrite, the selection it read
// is dropped.
func TestSwitchToAskReadsTheSelection(t *testing.T) {
	t.Run("to ask", func(t *testing.T) {
		sel := &fakeSelector{text: "the release slips to thursday"}
		model := &fakeLLM{text: "We ship Thursday."}
		h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) { c.Select = sel })
		id := h.start()
		h.waitRecorded(2)
		if len(sel.params()) != 0 {
			t.Fatalf("a dictation read the selection")
		}
		h.m.Switch(id, store.KindRewrite)
		h.speak(id, 4)
		end := h.rec.wait(t)
		reqs := model.requests()
		if end.State != Done || len(reqs) != 1 || !strings.Contains(reqs[0].Messages[len(reqs[0].Messages)-1].Content, "the release slips to thursday") {
			t.Fatalf("end %s, requests %+v", end.State, reqs)
		}
		if end.Selection != "the release slips to thursday" {
			t.Errorf("selection %q", end.Selection)
		}
		if p := sel.params(); len(p) != 1 || p[0].CopyTimeoutMS != rewriteCopyMS {
			t.Errorf("selection read %+v, want once as Rewrite reads it", p)
		}
	})
	t.Run("away from ask", func(t *testing.T) {
		sel := &fakeSelector{text: "the release slips to thursday"}
		model := &fakeLLM{text: "See you at five."}
		h := newHarness(t, &fakeFile{text: "see you at five"}, model, func(c *Config, s *settings.Settings) {
			c.Select = sel
			s.Features.Transcribe.Enhance = true
		})
		id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.rec.waitFor(t, "the selection", func(s Snapshot) bool { return s.Selection != "" })
		h.m.Switch(id, store.KindTranscribe)
		h.speak(id, 4)
		end := h.rec.wait(t)
		if end.State != Done || end.Selection != "" || end.Result != "See you at five." {
			t.Fatalf("end %s result %q selection %q", end.State, end.Result, end.Selection)
		}
		if got := h.text.pastes(); len(got) != 1 {
			t.Fatalf("pasted %q", got)
		}
	})
	t.Run("translate found none", func(t *testing.T) {
		sel := &fakeSelector{}
		model := &fakeLLM{text: "Write it."}
		h := newHarness(t, &fakeFile{text: "write that I am late"}, model, func(c *Config, s *settings.Settings) { c.Select = sel })
		id, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.rec.waitFor(t, "recording", func(s Snapshot) bool { return s.State == Recording })
		h.waitRecorded(2)
		h.m.Switch(id, store.KindRewrite)
		h.speak(id, 4)
		if end := h.rec.wait(t); end.State != Done || end.Kind != store.KindRewrite {
			t.Fatalf("end %s %s", end.State, end.Kind)
		}
		if p := sel.params(); len(p) != 1 {
			t.Errorf("selection read %d times, want Translate's one", len(p))
		}
	})
}

// TestSwitchRefused: a Switch changes nothing where the session's
// feature is not the user's to change (a try, a note, a text given at
// Start, a follow-up), to the feature it has, or once the speech is
// recognised.
func TestSwitchRefused(t *testing.T) {
	for _, tc := range []struct {
		name string
		req  StartRequest
	}{
		{"try", StartRequest{Kind: store.KindTranscribe, Target: slack, Try: true}},
		{"note", StartRequest{Kind: store.KindTranscribe, Target: slack, Note: true}},
		{"task", StartRequest{Kind: store.KindTranscribe, Target: slack, Task: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "Hello."}, nil)
			id, err := h.m.Start(tc.req)
			if err != nil {
				t.Fatal(err)
			}
			h.waitRecorded(1)
			if h.m.Switch(id, store.KindTranslate) {
				t.Fatal("switched")
			}
			h.m.Cancel(id)
			h.rec.wait(t)
		})
	}
	t.Run("same, unknown and ended", func(t *testing.T) {
		h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "Hello."}, nil)
		id := h.start()
		h.waitRecorded(1)
		if h.m.Switch(id, store.KindTranscribe) || h.m.Switch(id, "meeting") || h.m.Switch("other", store.KindTranslate) {
			t.Fatal("switched")
		}
		h.speak(id, 2)
		h.rec.wait(t)
		if h.m.Switch(id, store.KindTranslate) {
			t.Fatal("switched an ended session")
		}
	})
	t.Run("while recognising, not after", func(t *testing.T) {
		gate := make(chan struct{})
		model := &fakeLLM{text: "五点见。", pause: 300 * time.Millisecond}
		h := newHarness(t, &fakeFile{text: "see you at five", transcribeGate: gate}, model, func(c *Config, s *settings.Settings) {
			s.Features.Translate.ShowCard = false
		})
		id := h.start()
		h.speak(id, 5) // past MinRecording: a shorter one ends without recognition
		h.rec.waitFor(t, "recognizing", func(s Snapshot) bool { return s.State == Recognizing })
		if !h.m.Switch(id, store.KindTranslate) {
			t.Fatal("not switched while recognising")
		}
		close(gate)
		h.rec.waitFor(t, "composing", func(s Snapshot) bool { return s.State == Composing })
		if h.m.Switch(id, store.KindTranscribe) {
			t.Fatal("switched while composing")
		}
		if end := h.rec.wait(t); end.State != Done || end.Kind != store.KindTranslate {
			t.Fatalf("end %s %s %+v", end.State, end.Kind, end.Problem)
		}
	})
}

// TestSwitchOpensTheFeaturesModel: with the readiness lanes of an
// ordinary dictation, a Switch to Translate opens Translate's language
// model once the speech is recognised, and the dictation's clean-up model
// asks nothing.
func TestSwitchOpensTheFeaturesModel(t *testing.T) {
	cleanup := &fakeLLM{text: "Cleaned."}
	translate := &fakeLLM{text: "五点见。"}
	provider := &fakeFile{text: "see you at five"}
	h := newHarness(t, provider, cleanup, func(c *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = true
		s.Features.Translate.ShowCard = false
	})
	var mu sync.Mutex
	var kinds []Kind
	setIndependentResolvers(h, provider, func(_ context.Context, kind Kind, _ settings.Settings) LLMReadiness {
		mu.Lock()
		kinds = append(kinds, kind)
		mu.Unlock()
		if kind == store.KindTranslate {
			return LLMReadiness{LLM: translate, LLMInfo: Model{ID: "translator"}, Outcome: LLMAvailable}
		}
		return LLMReadiness{LLM: cleanup, LLMInfo: Model{ID: "cleaner"}, Outcome: LLMAvailable}
	})
	id := h.start()
	h.waitRecorded(2)
	h.m.Switch(id, store.KindTranslate)
	h.speak(id, 4)
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "五点见。" || end.LLM.ID != "translator" {
		t.Fatalf("end %s %q with %q", end.State, end.Result, end.LLM.ID)
	}
	if n := len(cleanup.requests()); n != 0 {
		t.Errorf("the clean-up model was asked %d times", n)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(kinds) == 0 || kinds[len(kinds)-1] != store.KindTranslate {
		t.Errorf("models opened for %v", kinds)
	}
}

// TestSwitchDropsTheHeadStart: a dictation asks the language model about
// its words ahead of Stop (Head Start); switched to Translate, nothing
// asks about them as a clean-up again at Stop: the one request is the
// translation.
func TestSwitchDropsTheHeadStart(t *testing.T) {
	const transcript = "we ship the new build on friday"
	model := newControlledLiveLLM(false)
	t.Cleanup(model.close)
	streamer := &fakeStreamer{final: transcript, silent: true, candidates: []string{transcript}}
	h := newHeadSession(t, streamer, model, nil)
	id := h.start()
	h.sent(10) // a second of speech: Head Start is on
	h.m.mu.Lock()
	r, _ := h.m.find(id)
	h.m.mu.Unlock()
	if !r.head.enabled.Load() {
		t.Fatal("Head Start is off before the switch")
	}
	if !h.m.Switch(id, store.KindTranslate) {
		t.Fatal("not switched")
	}
	if r.head.enabled.Load() {
		t.Error("Head Start stays on after leaving Transcribe: it would ask about the words again at Stop")
	}
	h.m.Stop(id)
	call := waitLiveCall(t, model, "the translation")
	if sys := call.request.Messages[0].Content; !strings.Contains(sys, "translator") {
		t.Errorf("the first request is not the translation: %.120q", sys)
	}
	call.complete(t, "我们周五发布新版本。", nil)
	if end := h.rec.wait(t); end.Result != "我们周五发布新版本。" || end.Problem != nil || model.requestCount() != 1 {
		t.Errorf("end %q %v, %d requests", end.Result, end.Problem, model.requestCount())
	}
}
