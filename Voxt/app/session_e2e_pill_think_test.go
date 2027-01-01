package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestPillThinkingLevelEndToEnd (#3940): a level chosen in the pill's
// menu while the language model cleans up the dictation ends that
// request and asks again for the same text with the level; only that
// answer is pasted and kept, the snapshot says the level, and the
// service's setting stays.
func TestPillThinkingLevelEndToEnd(t *testing.T) {
	recorded := make(chan int, 2)
	chat := &fakeChat{text: "Hello, VoxtNew.", delay: time.Minute}
	chat.onRequest = func() { recorded <- len(chat.requests()) }
	set, keys, _ := fileSetup(t, "hello aura link", chat)
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(400, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, set, keys)
	a.pump("the model's step", func() bool {
		return a.sess.State == session.Composing && a.sess.CanSkip
	})
	select {
	case n := <-recorded:
		if n != 1 {
			t.Fatalf("the first request is recorded: got %d", n)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the model did not receive the request")
	}
	chat.mu.Lock()
	chat.delay = 0
	chat.mu.Unlock()
	// The pill's menu (the local model here takes no levels, so no
	// capsule). The cancel shortcut closes it first: the step goes on.
	a.answer.ui.langOpen, a.answer.ui.thinkMenu, a.answer.ui.pillMenu = true, true, true
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
	time.Sleep(50 * time.Millisecond)
	if a.answer.ui.langOpen || a.answer.ui.pillMenu || a.sess.State != session.Composing || len(chat.requests()) != 1 {
		t.Fatalf("Escape on the menu: open %v, %s, %d requests", a.answer.ui.langOpen, a.sess.State, len(chat.requests()))
	}
	a.answer.ui.langOpen, a.answer.ui.thinkMenu, a.answer.ui.pillMenu = true, true, true
	off := llm.Thinking{Mode: llm.ThinkOff}
	a.chooseThinking(sessionThinkingValueOf(&off))
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if s := a.sess; s.State != session.Done || s.Problem != nil || s.Result != "Hello, VoxtNew." || s.Thinking == nil || *s.Thinking != off {
		t.Fatalf("end %s %+v %q %+v", s.State, s.Problem, s.Result, s.Thinking)
	}
	if a.answer.ui.langOpen || a.answer.ui.pillMenu {
		t.Error("the menu stayed open")
	}
	reqs := chat.requests()
	if len(reqs) != 2 || reqs[0]["thinking"] != nil || reqs[1]["thinking"] != off {
		t.Errorf("requests %d: %v", len(reqs), reqs)
	}
	a.pump("the paste", func() bool { return len(a.pasted()) > 0 })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "Hello, VoxtNew." {
		t.Errorf("pasted %+v", p)
	}
	if es := a.history(); len(es) != 1 || es[0].Status != store.StatusDone || es[0].Result != "Hello, VoxtNew." {
		t.Errorf("history %+v", es)
	}
}

// TestThinkingDefaultNamed (#3957): the menu's first row, the service's
// own setting, names that level ("On (default)"), never "As in
// settings"; its label says it too (the working capsule no longer shows
// it, spec 4.2). A change on the Language models
// page shows in the menu at once: both read the one setting.
func TestThinkingDefaultNamed(t *testing.T) {
	t.Cleanup(func() { i18n.SetLocale("en") })
	for _, lang := range []string{"en", "zh-Hans"} {
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) {
			s.General.Language = lang
			s.Providers.LLM = []settings.Provider{{ID: "deepseek", Generation: settings.Generation{Thinking: llm.ThinkOn}}}
		})
		// Translate and Rewrite keep their recording preview; Transcribe still
		// exercises the working capsule's thinking controls.
		snap(a, session.Snapshot{Kind: store.KindTranscribe, State: session.Composing, LLM: session.Model{ID: "deepseek"}, Raw: "make it shorter"})
		on, off := i18n.T("%s (default)", i18n.T("On")), i18n.T("Thinking level: %s (default)", i18n.T("On"))
		// The capsule names the setting, not an action (#4066).
		if want := map[string]string{"en": "Thinking level: On (default)", "zh-Hans": "思考强度：已开启（默认）"}[lang]; off != want {
			t.Errorf("%s: capsule %q, want %q", lang, off, want)
		}
		if got := a.ov.projection.view.Pill.ThinkingLabel; got != off {
			t.Errorf("%s: label %q, want %q", lang, got, off)
		}
		a.togglePillThinkMenu()
		m := a.ov.lang.frame
		mt := hudTester(a.langMenuView, m.Width, m.Height)
		frames(mt)
		if !has(mt, on) || has(mt, "As in settings") || has(mt, "按设置") {
			t.Errorf("%s: menu %q, want %q first", lang, firstTexts(mt), on)
		}
		// The Language models page sets High: the menu says so.
		a.updateSettings(func(s *settings.Settings) {
			s.Providers.LLM[0].Generation = settings.Generation{Thinking: llm.ThinkEffort, ThinkingEffort: "high"}
		})
		frames(mt)
		if high := i18n.T("%s (default)", i18n.T("High")); !has(mt, high) {
			t.Errorf("%s: after the setting changed, menu %q, want %q", lang, firstTexts(mt), high)
		}
	}
}
