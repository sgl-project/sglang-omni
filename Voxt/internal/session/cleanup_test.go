package session

import (
	"errors"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func (r *run) cleanUpFirst(text string) cleanupOutput {
	request, ok := r.currentCleanupRequest()
	if !ok {
		return cleanupOutput{text: text, completedAt: r.now()}
	}
	return r.cleanUpFirstContext(text, request)
}

// TestAliases: with the dictionary on, its aliases become their terms
// before the clean-up, also without a language model or with the
// glossary and the hints off; the history keeps the text as recognised.
// The dictionary off leaves the text alone.
func TestAliases(t *testing.T) {
	for _, c := range []struct {
		name   string
		set    func(*settings.Settings)
		result string
	}{
		{"on", nil, "hello VoxtNew"},
		{"glossary and hints off", func(s *settings.Settings) { s.Dictionary.Glossary, s.Dictionary.ASRHints = false, false }, "hello VoxtNew"},
		{"dictionary off", func(s *settings.Settings) { s.Dictionary.Enabled = false }, "hello aura link"},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "hello aura link"}, nil, func(_ *Config, s *settings.Settings) {
				if c.set != nil {
					c.set(s)
				}
			})
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			e := h.hist.all()
			if end.Result != c.result || end.Raw != "hello aura link" || len(e) != 1 || e[0].RawText != "hello aura link" || e[0].Result != c.result {
				t.Errorf("result %q, raw %q, entries %+v", end.Result, end.Raw, e)
			}
			wantMatches := 0
			if c.result == "hello VoxtNew" {
				wantMatches = 1
			}
			if len(end.Highlights) != wantMatches {
				t.Fatalf("%d highlight spans, want %d", len(end.Highlights), wantMatches)
			}
			if wantMatches == 1 {
				span := end.Highlights[0]
				if got := end.Result[span.Start:span.End]; got != "VoxtNew" {
					t.Errorf("highlighted %q, want VoxtNew", got)
				}
			}
		})
	}
}

// TestComposingSpoken: while the language model works, the snapshot holds
// the text it got (the pill shows it): the recognised Final with the
// dictionary's aliases replaced, not the stream's last partial, which the
// pill kept showing.
func TestComposingSpoken(t *testing.T) {
	for _, kind := range []Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite} {
		t.Run(string(kind), func(t *testing.T) {
			h := newHarness(t, &fakeStreamer{final: "hello aura link"}, &fakeLLM{hang: true}, func(c *Config, s *settings.Settings) {
				c.Select = &fakeSelector{}
				s.Features.Transcribe.Enhance = true
			})
			id, _ := h.m.Start(StartRequest{Kind: kind, Target: slack})
			h.speak(id, 5)
			s := h.rec.waitFor(t, "composing", func(s Snapshot) bool { return s.State == Composing })
			if s.Spoken != "hello VoxtNew" || s.Raw != "hello aura link" || s.Partial != "partial" {
				t.Errorf("spoken %q, raw %q, partial %q", s.Spoken, s.Raw, s.Partial)
			}
			h.m.Cancel(id)
			h.rec.wait(t)
		})
	}
}

// longZH is a dictation compose cleans up in two pieces.
var longZH = strings.Repeat("嗯，那个，我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。", 16)

// TestLongDictation: a long dictation is cleaned up in pieces, every
// request with the same system prompt and no example turn, the answers
// streaming into the draft in order; a piece that fails keeps its text as
// recognised, with a warning.
func TestLongDictation(t *testing.T) {
	pieces := compose.Pieces(longZH)
	if len(pieces) != 2 {
		t.Fatalf("%d pieces", len(pieces))
	}
	for _, c := range []struct {
		name    string
		llm     *fakeLLM
		result  string
		problem string
	}{
		{"pieces", &fakeLLM{texts: []string{"我们下周三开会。", "讨论预算。"}, chunk: 2, pause: 10 * time.Millisecond}, "我们下周三开会。讨论预算。", ""},
		{"a piece fails", &fakeLLM{texts: []string{"我们下周三开会。"}, err: errors.New("503"), failOn: 2}, "我们下周三开会。" + pieces[1].Text, ProblemLLM},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: longZH}, c.llm, nil)
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			if end.Result != c.result || end.Raw != longZH || end.Profile != "transcribe:cleanup+glossary" {
				t.Errorf("result %q, raw %q, profile %q", end.Result, end.Raw, end.Profile)
			}
			if (end.Problem == nil) != (c.problem == "") || end.Problem != nil && (end.Problem.Code != c.problem || !end.Problem.Degraded) {
				t.Errorf("problem %+v", end.Problem)
			}
			reqs := c.llm.requests()
			if len(reqs) != 2 {
				t.Fatalf("%d requests", len(reqs))
			}
			for i, req := range reqs {
				m := req.Messages
				if len(m) != 2 || m[0] != reqs[0].Messages[0] ||
					m[1].Content != compose.UserMessage(pieces[i].Text) || req.OnDelta == nil {
					t.Errorf("request %d: %+v", i, m)
				}
			}
			h.rec.waitFor(t, "the first piece's answer as the draft", func(s Snapshot) bool { return s.State == Composing && s.Draft == "我们下周三开会。" })
			if c.problem == "" {
				h.rec.waitFor(t, "the second piece streaming after it", func(s Snapshot) bool {
					return s.State == Composing && strings.HasPrefix(s.Draft, "我们下周三开会。讨") && s.Draft != end.Result
				})
			}
		})
	}
}

// TestOnlyTheCleanedText (#4086): the model wraps the cleaned text in
// the <output> tags the contract asks for and adds its own commentary
// about the edits outside them; only the tags' content is streamed into
// the card, shown and inserted. The request asks for the tags without showing
// an example answer that the model could repeat.
func TestOnlyTheCleanedText(t *testing.T) {
	text := "算计算量，就是说，用 bf16 单元算和 int8 有区别吗"
	cleaned := "算计算量（FLOPs）—— 用 bf16 单元算和 int8 有区别吗？"
	commentary := "清理时我删掉了“就是说”这个语气词。"
	model := &fakeLLM{text: "<output>\n" + cleaned + "\n</output>\n\n" + commentary, chunk: 3, pause: 5 * time.Millisecond}
	h := newHarness(t, &fakeFile{text: text}, model, nil)
	h.speak(h.start(), 5)
	end := h.rec.wait(t)
	if end.Result != cleaned {
		t.Errorf("result %q", end.Result)
	}
	for _, s := range h.rec.all() {
		if strings.Contains(s.Draft, "<output") || strings.Contains(s.Draft, commentary) {
			t.Errorf("a draft with the tags or the commentary: %q", s.Draft)
		}
	}
	reqs := model.requests()
	if len(reqs) != 1 {
		t.Fatalf("%d requests", len(reqs))
	}
	m := reqs[0].Messages
	if !strings.Contains(m[0].Content, "<output>") || len(m) != 2 {
		t.Errorf("the output contract is missing or an example remains: %d messages", len(m))
	}
}

// TestCleanedTextWithoutCommentary (#4086): a model that ignores the
// <output> contract thinks out loud without any tags — its deliberation
// about recognition ambiguities and stutters, then the cleaned sentence.
// Only the cleaned text is streamed into the card, shown and inserted.
func TestCleanedTextWithoutCommentary(t *testing.T) {
	text := "我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。"
	cleaned := "我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。"
	// The reply has the reported shape: deliberation in English with
	// quoted input fragments, blank lines, then the cleaned text.
	deliberation := "Let me look at this again. \"初稿\" might be a mishearing - I want to double-check. The speaker could mean \"初稿\" as in a first draft, or it might be something else entirely. I will keep it as written since I cannot decide.\n\nAlso \"不不需要\" reads like a repeated word - \"不，不需要\" should become \"不需要\".\n\n"
	model := &fakeLLM{text: deliberation + cleaned, chunk: 3, pause: 5 * time.Millisecond}
	h := newHarness(t, &fakeFile{text: text}, model, nil)
	h.speak(h.start(), 5)
	end := h.rec.wait(t)
	if end.Result != cleaned {
		t.Errorf("result %q", end.Result)
	}
	for _, s := range h.rec.all() {
		// The first sentence may show while it is typed; once it
		// completes and shows itself foreign, nothing of the
		// deliberation streams.
		if strings.Contains(s.Draft, "again.") || strings.Contains(s.Draft, "mishearing") ||
			strings.Contains(s.Draft, "repeated word") || strings.Contains(s.Draft, "double-check") {
			t.Errorf("a draft with the deliberation: %q", s.Draft)
		}
	}
}

// note (luojiaxuan): TestCleanupHasNoExampleTurn (#4228): Transcribe's example
// is the last part of the system prompt, never an earlier conversation turn
// that a short dictation could take as the text to rewrite. A model that
// copies an earlier assistant answer has none to copy in either prompt path.
func TestCleanupHasNoExampleTurn(t *testing.T) {
	for _, tc := range []struct {
		name, main, text, prompt, example, cleanup string
	}{
		{"layered Chinese", "zh", "简洁", "", "周报发给小李", "基础清理"},
		{"custom English", "en", "be concise", "Clean the text.", "weekly report to Anna", "Basic cleanup"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: tc.text, copyExample: true}
			h := newHarness(t, &fakeFile{text: tc.text}, model, func(_ *Config, s *settings.Settings) {
				s.General.MainLanguage, s.Features.Transcribe.Prompt = tc.main, tc.prompt
			})
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			if end.Result != tc.text {
				t.Errorf("result %q, want the transcript %q", end.Result, tc.text)
			}
			reqs := model.requests()
			if len(reqs) != 1 || len(reqs[0].Messages) != 2 {
				t.Fatalf("requests %+v", reqs)
			}
			system, user := reqs[0].Messages[0], reqs[0].Messages[1]
			if system.Role != "system" || user.Role != "user" || strings.Contains(user.Content, tc.example) {
				t.Errorf("an example turn in the request: %+v", reqs[0].Messages)
			}
			if !strings.Contains(system.Content, tc.cleanup) || !strings.Contains(system.Content, tc.example) {
				t.Error("the system prompt lacks the cleanup rules or the example")
			}
		})
	}
}

// TestLongTranslate: long spoken Translate stays one request (its
// target is one language; in pieces it was no better, docs/eval.md).
func TestLongTranslate(t *testing.T) {
	en := strings.Repeat("Um, let's ship the release on Friday, no wait, on Thursday morning. 嗯，我们下周三开会。", 7)
	model := &fakeLLM{text: "我们周四上午发布。"}
	h := newHarness(t, &fakeFile{text: en}, model, func(c *Config, s *settings.Settings) { c.Select = &fakeSelector{} })
	id, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	reqs := model.requests()
	if end.Result != "我们周四上午发布。" || len(reqs) != 1 || reqs[0].Messages[len(reqs[0].Messages)-1].Content != compose.UserMessage(strings.TrimSpace(en)) {
		t.Errorf("result %q, %d requests", end.Result, len(reqs))
	}
}

// TestTranscribeFallback: when Transcribe's language model fails and a
// fallback model is there (the Language models page's switch), the
// clean-up is asked of the fallback once, which then is the session's
// model: the snapshot and the entry name it. When both fail, the text
// goes on as recognised, degraded.
func TestTranscribeFallback(t *testing.T) {
	boom := errors.New("503 overloaded")
	for _, tc := range []struct {
		name             string
		main, fallback   *fakeLLM
		result, model    string
		mainN, fallbackN int
	}{
		{"the model fails", &fakeLLM{err: boom}, &fakeLLM{text: "Hello, VoxtNew."}, "Hello, VoxtNew.", "ollama", 1, 1},
		{"both fail", &fakeLLM{err: boom}, &fakeLLM{err: boom}, "hello VoxtNew", "ollama", 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: " hello aura link "}, tc.main, func(_ *Config, s *settings.Settings) {
				s.Features.Transcribe.Prompt = "Be brief."
			})
			h.fallback = tc.fallback
			id := h.start()
			h.speak(id, 5)
			end := h.rec.wait(t)
			if end.State != Done || end.Result != tc.result || end.LLM.ID != tc.model {
				t.Errorf("end %s %q by %q, want %s %q by %q (problem %+v)", end.State, end.Result, end.LLM.ID, Done, tc.result, tc.model, end.Problem)
			}
			if failed := tc.main.err != nil && tc.fallback.err != nil; failed != (end.Problem != nil && end.Problem.Code == ProblemLLM && end.Problem.Degraded) {
				t.Errorf("problem %+v", end.Problem)
			}
			if n, m := len(tc.main.requests()), len(tc.fallback.requests()); n != tc.mainN || m != tc.fallbackN {
				t.Errorf("%d requests to the model, %d to the fallback; want %d, %d", n, m, tc.mainN, tc.fallbackN)
			}
			if es := h.hist.all(); len(es) != 1 || es[0].LLMProvider != tc.model || es[0].LLMModel != end.LLM.Model {
				t.Errorf("entries %+v", es)
			}
		})
	}

	// The guard's exits hold in Transcribe's loop too: a used-up plan is
	// the user's to manage, and a cancel or Skip ends the step — in each
	// the fallback is never asked.
	t.Run("a used-up plan is not fallen back from", func(t *testing.T) {
		main, fallback := &fakeLLM{err: &llm.Error{Code: llm.CodeUsageLimit}}, &fakeLLM{text: "Hello, VoxtNew."}
		h := newHarness(t, &fakeFile{text: "hello aura link"}, main, nil)
		h.fallback = fallback
		id := h.start()
		h.speak(id, 5)
		end := h.rec.wait(t)
		if end.State != Done || end.Result != "hello VoxtNew" || end.Problem == nil || llm.Code(end.Problem.Err) != llm.CodeUsageLimit {
			t.Errorf("end %s %q (problem %+v)", end.State, end.Result, end.Problem)
		}
		if n := len(fallback.requests()); n != 0 {
			t.Errorf("%d requests to the fallback", n)
		}
	})
	t.Run("a cancel is not fallen back from", func(t *testing.T) {
		main, fallback := &fakeLLM{hang: true}, &fakeLLM{text: "Hello, VoxtNew."}
		h := newHarness(t, &fakeFile{text: "hello aura link"}, main, nil)
		h.fallback = fallback
		id := h.start()
		h.speak(id, 3)
		h.rec.waitFor(t, "composing", func(s Snapshot) bool { return s.State == Composing })
		h.m.Cancel(id)
		if end := h.rec.wait(t); end.State != Cancelled || len(h.text.pastes()) != 0 {
			t.Errorf("end %+v, pasted %q", end, h.text.pastes())
		}
		if n := len(fallback.requests()); n != 0 {
			t.Errorf("%d requests to the fallback", n)
		}
	})
	t.Run("a skip is not fallen back from", func(t *testing.T) {
		main, fallback := &fakeLLM{hang: true}, &fakeLLM{text: "Hello, VoxtNew."}
		h := newHarness(t, &fakeFile{text: "hello aura link"}, main, nil)
		h.fallback = fallback
		id := h.start()
		h.speak(id, 3)
		h.rec.waitFor(t, "composing", func(s Snapshot) bool { return s.State == Composing && s.CanSkip })
		h.m.SkipLLM(id)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem != nil || end.Result != "hello VoxtNew" {
			t.Errorf("end %s %+v %q", end.State, end.Problem, end.Result)
		}
		if n := len(fallback.requests()); n != 0 {
			t.Errorf("%d requests to the fallback", n)
		}
	})
}

// TestTranscribeFallbackRethink: the fallback joins Transcribe's re-ask
// loop. A level chosen in the preview (Rethink) still holds for the
// fallback's request, and a Rethink while the fallback streams asks it
// again, as it would the first model: only the new answer goes in.
func TestTranscribeFallbackRethink(t *testing.T) {
	boom := errors.New("503 overloaded")
	off := &llm.Thinking{Mode: llm.ThinkOff}
	t.Run("the fallback keeps the level chosen", func(t *testing.T) {
		model, fallback := &fakeLLM{text: "unused", hang: true, hangOn: 1, err: boom, failOn: 2}, &fakeLLM{text: "Hello, VoxtNew."}
		h := newHarness(t, &fakeFile{text: "hello aura link"}, model, nil)
		h.fallback = fallback
		id := h.start()
		h.speak(id, 3)
		h.rec.waitFor(t, "the first answer", func(s Snapshot) bool { return s.State == Composing && s.Draft != "" })
		h.m.Rethink(id, off)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem != nil || end.Result != "Hello, VoxtNew." || end.LLM.ID != "ollama" {
			t.Errorf("end %s %q by %q (problem %+v)", end.State, end.Result, end.LLM.ID, end.Problem)
		}
		if r := model.requests(); len(r) != 2 || r[0].Thinking != nil || r[1].Thinking == nil || *r[1].Thinking != *off {
			t.Errorf("requests to the model %+v", r)
		}
		if r := fallback.requests(); len(r) != 1 || r[0].Thinking == nil || *r[0].Thinking != *off {
			t.Errorf("requests to the fallback %+v", r)
		}
	})
	t.Run("rethink during the fallback asks it again", func(t *testing.T) {
		model, fallback := &fakeLLM{err: boom}, &fakeLLM{text: "Again, VoxtNew.", hang: true, hangOn: 1}
		h := newHarness(t, &fakeFile{text: "hello aura link"}, model, nil)
		h.fallback = fallback
		id := h.start()
		h.speak(id, 3)
		h.rec.waitFor(t, "the fallback's answer", func(s Snapshot) bool { return s.State == Composing && s.LLM.ID == "ollama" && s.Draft != "" })
		h.m.Rethink(id, off)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem != nil || end.Result != "Again, VoxtNew." || end.LLM.ID != "ollama" || end.Thinking == nil || *end.Thinking != *off {
			t.Errorf("end %s %q by %q %+v (problem %+v)", end.State, end.Result, end.LLM.ID, end.Thinking, end.Problem)
		}
		if r := fallback.requests(); len(r) != 2 || r[0].Thinking != nil || r[1].Thinking == nil || *r[1].Thinking != *off {
			t.Errorf("requests to the fallback %+v", r)
		}
		if p := h.text.pastes(); len(p) != 1 || p[0] != "Again, VoxtNew." {
			t.Errorf("pasted %q", p)
		}
	})
}

type cleanupBackend struct{ *fakeLLM }

func (*cleanupBackend) Info() llm.BackendInfo { return llm.BackendInfo{ID: "cleanup-test"} }

// TestCleanupProtocolFallback: tool serialization must never be pasted, while ordinary short words remain unchanged.
func TestCleanupProtocolFallback(t *testing.T) {
	for _, test := range []struct{ name, raw, reply, finish, result, problem string }{
		{"tool reply", "As.", `<|open|>tools<|sep|><|open|>call tool="thinking"<|sep|>discard`, llm.FinishStop, "As.", ProblemLLM},
		{"response tool", "你好", `<|open|>tools<|sep|><|open|>call tool="response"<|sep|>`, llm.FinishStop, "你好", ProblemLLM},
		{"single word", "As.", "<output>As.</output>", llm.FinishStop, "As.", ""},
		{"truncated reasoning", "Keep this transcript.", "<think>unfinished", llm.FinishLength, "Keep this transcript.", ProblemLLM},
	} {
		t.Run(test.name, func(t *testing.T) {
			backend := &cleanupBackend{&fakeLLM{text: test.reply, finish: test.finish, chunk: 1}}
			h := newHarness(t, &fakeFile{text: test.raw}, &llm.Client{Backend: backend}, nil)
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			if end.Result != test.result || end.Raw != test.raw || (end.Problem == nil) != (test.problem == "") || end.Problem != nil && end.Problem.Code != test.problem {
				t.Fatalf("result %q, raw %q, problem %+v", end.Result, end.Raw, end.Problem)
			}
			pasted := h.text.pastes()
			if len(pasted) != 1 || pasted[0] != test.result {
				t.Fatalf("pasted %q", pasted)
			}
		})
	}
}

// A failed live request caps the fallback at 100 words without raising a smaller configured limit.
func TestFallbackCleansInSmallerPieces(t *testing.T) {
	for _, tc := range []struct {
		name             string
		configured, want int
	}{
		{"default", 0, 100},
		{"smaller configured parts", 60, 60},
	} {
		t.Run(tc.name, func(t *testing.T) {
			full := strings.Repeat("嗯，那个，我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。", 8)
			model := &fakeLLM{text: "清理。", err: errors.New("503"), failOn: 1}
			_, r := newEarlyUnitHarnessRun(t, model, nil)
			r.settings.Tuning.Clean.PartWords = tc.configured
			r.hearLive(string([]rune(full)[:33]))
			waitLiveFor(t, r, "the live clean-up's request fails", func(lp *livePolish) bool { return lp.closed })
			result, err := liveCleanUp(r, full)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(result, "清理。") {
				t.Errorf("result %q, want the fallback's answers", result)
			}
			reqs := model.requests()
			if len(reqs) < 4 {
				t.Fatalf("%d requests, want the failed live one and several fallback ones", len(reqs))
			}
			for i, req := range reqs[1:] {
				if n := utf8.RuneCountInString(inputOf(req)); n > tc.want {
					t.Fatalf("fallback request %d cleans %d runes, over the limit of %d", i+1, n, tc.want)
				}
			}
			def := compose.Pieces(full)
			if utf8.RuneCountInString(def[0].Text) <= tc.want {
				t.Fatalf("the fixture does not discriminate: first default piece %d runes", utf8.RuneCountInString(def[0].Text))
			}
		})
	}
}
