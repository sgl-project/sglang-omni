package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLLMWaitSavedCustom (#3941): every custom wait an earlier version
// could save keeps its value and duration and shows as what it is, not
// as the nearest preset.
func TestLLMWaitSavedCustom(t *testing.T) {
	a, _, _ := newTestApp(t)
	for minutes := 1; minutes <= settings.WaitMaxMinutes; minutes++ {
		value := settings.WaitMinutes(minutes)
		t.Run(value, func(t *testing.T) {
			loaded, err := settings.Migrate([]byte(`{"version":4,"models":{"llmWait":"` + value + `"}}`))
			if err != nil {
				t.Fatal(err)
			}
			want := time.Duration(minutes) * time.Minute
			if got := loaded.Models.LLMWaitFor(); got != want {
				t.Fatalf("loaded wait %v, want %v", got, want)
			}
			a.updateSettings(func(s *settings.Settings) { s.Models = loaded.Models })
			if got := a.settings.Get().Models.LLMWait; got != value {
				t.Errorf("saving the wait changed it to %q", got)
			}
			if got := a.settings.Get().Models.LLMWaitFor(); got != want {
				t.Errorf("wait %v, want %v", got, want)
			}
		})
	}
}

// TestSkipLLMPill (#3821): while the language model works on speech that
// can go in as said and is slow (pillSkipAfter), the working capsule
// shows Use transcript inside the face and takes the pointer, with the
// live text in one line or in lines (the default); Rewrite's has none.
func TestSkipLLMPill(t *testing.T) {
	t.Cleanup(func() { i18n.SetLocale("en") })
	for _, c := range []struct {
		lang  string
		lines bool
	}{{"en", false}, {"zh-Hans", false}, {"en", true}, {"zh-Hans", true}} { // lines: a fresh install's
		lang := c.lang
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines, s.General.Language = c.lines, lang })
		label := i18n.T("Use transcript")
		snap(a, session.Snapshot{Kind: store.KindTranscribe, State: session.Composing, CanSkip: true, Partial: "so the release moves to thursday",
			StoppedAt: time.Now().Add(-pillSkipAfter - time.Second)})
		tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		frames(tt)
		a.overlaySync() // the label measured
		tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		frames(tt)
		r, ok := tt.Find(label)
		if a.ov.mode != ovWorking || !ok || a.ov.passThrough {
			t.Fatalf("%s: mode %v, %q found %v, pass %v; texts %q", lang, a.ov.mode, label, ok, a.ov.passThrough, firstTexts(tt))
		}
		if right := float32(layout.Pad + a.ov.w); r.X+r.W > right {
			t.Errorf("%s: the button ends at %v, past the face's %v", lang, r.X+r.W, right)
		}

		snap(a, session.Snapshot{ID: "s2", Kind: store.KindRewrite, State: session.Composing, Partial: "make it shorter", Selection: "x"})
		frames(tt)
		if has(tt, label) {
			t.Errorf("%s: Rewrite's pill: %q", lang, firstTexts(tt))
		}
	}
}

// TestSkipLLMEndToEnd (#3821): with the model slow, Use transcript in the
// pill, or the cancel shortcut, ends the language model step and the
// recognised text is pasted and kept; the model's answer never comes.
func TestSkipLLMEndToEnd(t *testing.T) {
	for _, how := range []string{"button", "shortcut"} {
		t.Run(how, func(t *testing.T) {
			chat := &fakeChat{text: "So the release moves to Thursday.", delay: time.Minute}
			set, keys, _ := fileSetup(t, "so the release moves to thursday", chat)
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(400, "transcribe/0", proto.PhaseTrigger))
			a := newSessionApp(t, ev, func(s *settings.Settings) { set(s); s.Overlay.LiveLines = false }, keys)
			a.pump("the model's step", func() bool { return a.sess.State == session.Composing && a.sess.CanSkip })
			if how == "button" {
				// Use transcript shows once the work has run pillSkipAfter:
				// as if the recording had stopped that long ago.
				a.sess.StoppedAt = a.sess.StoppedAt.Add(-pillSkipAfter)
				a.overlaySync() // what a frame would ask for (TestSlowCapsuleGrows)
				tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
				click(t, tt, "Use transcript")
			} else {
				a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
			}
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if a.sess.State != session.Done || a.sess.Problem != nil {
				t.Fatalf("end %s %+v", a.sess.State, a.sess.Problem)
			}
			a.pump("the paste", func() bool { return len(a.pasted()) > 0 })
			if p := a.pasted(); len(p) != 1 || !strings.Contains(p[0].Text, "so the release moves to thursday") {
				t.Errorf("pasted %+v", p)
			}
			if es := a.history(); len(es) != 1 || es[0].Status != store.StatusDone {
				t.Errorf("history %+v", es)
			}
		})
	}
}
