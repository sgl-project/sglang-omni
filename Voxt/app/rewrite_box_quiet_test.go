package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestAskWithoutSpeechKeepsTheBox: an Ask
// that heard nothing, too short or silent, leaves its box open, the text
// box focused for the instruction to be typed, Send off until there is
// one, and no "Nothing was heard" notice. The box used to close.
func TestAskWithoutSpeechKeepsTheBox(t *testing.T) {
	for _, c := range []struct {
		name      string
		stop      int // ms
		selection string
		want      string
		problem   string
	}{
		{"silent, a selection", 500, "Good morning.", "Type what to do with the selected text", session.ProblemNoSpeech},
		{"silent, no selection", 500, "", "Type what to do", session.ProblemNoSpeech},
		{"too short", 50, "Good morning.", "Type what to do with the selected text", session.ProblemTooShort},
	} {
		t.Run(c.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "", &fakeChat{text: "unused"})
			opts := ""
			if c.selection != "" {
				opts = helpertest.Opt("selection", c.selection) + ","
			}
			ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(c.stop, "rewrite/0", proto.PhaseTrigger))
			a := newSessionApp(t, opts+ev, func(s *settings.Settings) { set(s); s.Features.Rewrite.ShowCard = true }, keys)
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if p := a.sess.Problem; p == nil || p.Code != c.problem {
				t.Fatalf("ended %s with %+v, want %s", a.sess.State, p, c.problem)
			}
			v := a.boxViewState()
			if !a.box.open || !a.box.shown || a.box.session != "" || !v.FocusText || v.CanSend || v.EditorPlaceholder != c.want {
				t.Fatalf("box open %v shown %v session %q: focus %v, send %v, placeholder %q", a.box.open, a.box.shown, a.box.session, v.FocusText, v.CanSend, v.EditorPlaceholder)
			}
			if a.notice != nil {
				t.Errorf("a notice beside the box: %+v", a.notice)
			}
		})
	}
}
