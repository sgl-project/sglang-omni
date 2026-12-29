package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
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

// TestSkipLLMEndToEnd (#3821): with the model slow, the cancel shortcut
// ends the language model step, and the recognised text is pasted and kept; the model's answer never comes.
func TestSkipLLMEndToEnd(t *testing.T) {
	chat := &fakeChat{text: "So the release moves to Thursday.", delay: time.Minute}
	set, keys, _ := fileSetup(t, "so the release moves to thursday", chat)
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(400, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) { set(s); s.Overlay.LiveLines = false }, keys)
	a.pump("the model's step", func() bool { return a.sess.State == session.Composing && a.sess.CanSkip })
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})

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
}

// TestPillUseTranscriptEndToEnd: the pill's own button appears while the
// language model polishes and activating it by mouse or keyboard uses the
// recognised text without waiting for that model, sharing the answer card's
// skipLLM action. The centered word's full-width layer must not cover it.
func TestPillUseTranscriptEndToEnd(t *testing.T) {
	for _, activation := range []string{"mouse", "keyboard"} {
		t.Run(activation, func(t *testing.T) {
			chat := &fakeChat{text: "So the release moves to Thursday.", delay: time.Minute}
			set, keys, _ := fileSetup(t, "so the release moves to thursday", chat)
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(400, "transcribe/0", proto.PhaseTrigger))
			a := newSessionApp(t, ev, func(s *settings.Settings) { set(s); s.Overlay.LiveLines = false }, keys)
			a.pump("the model's step", func() bool { return a.sess.State == session.Composing && a.sess.CanSkip })
			a.overlaySync()
			tt := hudTester(a.overlayView, a.ov.frame.Width, a.ov.frame.Height)
			if _, ok := tt.Find("Use transcript"); !ok {
				t.Fatalf("no Use transcript while polishing: %q", firstTexts(tt))
			}
			if activation == "keyboard" {
				tt.Key(0, ui.KeyTab)
				frames(tt)
				if !tt.Focused("Use transcript") {
					t.Fatalf("Tab did not focus Use transcript: %q", firstTexts(tt))
				}
				tt.Key(0, ui.KeyEnter)
				frames(tt)
			} else {
				click(t, tt, "Use transcript")
			}

			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if a.sess.State != session.Done || a.sess.Problem != nil {
				t.Fatalf("end %s %+v", a.sess.State, a.sess.Problem)
			}
			a.pump("the paste", func() bool { return len(a.pasted()) > 0 })
			if p := a.pasted(); len(p) != 1 || !strings.Contains(p[0].Text, "so the release moves to thursday") {
				t.Errorf("pasted %+v", p)
			}
		})
	}
}
