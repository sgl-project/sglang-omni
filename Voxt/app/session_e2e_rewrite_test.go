package main

// Whole sessions of Rewrite on Linux (the fakes are in
// local_fakes_test.go, the app in session_e2e_test.go).

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteAnswerFollowUp: nothing selected and nothing takes text: the
// JSON answer streams into the card with its title; the Rewrite shortcut
// on the card records a follow-up, sent with the conversation so far,
// answered in plain text into the card's conversation.
func TestRewriteAnswerFollowUp(t *testing.T) {
	chat := &fakeChat{texts: []string{`{"title":"Late","content":"Sorry, I am running late."}`, "Running late."}}
	set, keys, tr := fileSetup(t, "write that I am late", chat)
	ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "rewrite/0", proto.PhaseTrigger))
	a := newSessionApp(t, "readonly,"+ev, set, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.Result != "Sorry, I am running late." || a.sess.Title != "Late" || !a.answer.open || a.answer.title != "Late" || len(a.answer.turns) != 1 {
		t.Fatalf("end %+v card %+v", a.sess, a.answer)
	}
	if reqs := chat.requests(); reqs[0]["response_format"] == nil {
		t.Errorf("no JSON asked: %v", reqs[0])
	}
	// The follow-up: the shortcut, a moment of speech, the shortcut.
	tr.setText("shorter")
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "rewrite/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
	// !Before, not After: Windows's coarse clock can give the shortcut and
	// the first audio one timestamp.
	a.pump("the follow-up's recording", func() bool { return a.sess.State == session.Recording && !a.sess.HeardAt.Before(a.sess.StartedAt) })
	// It records in the same card, the conversation above the text box.
	if v := a.boxViewState(); !a.answer.open || !a.answer.conversation || !a.boxHoldsCard(a.overlayModeNow()) || !v.Conversation || !v.Recording {
		t.Errorf("card %v overlay %s while recording: %+v", a.answer.open, a.overlayModeNow(), v)
	}
	// At least 400 ms recorded, over the shortest recording kept: the
	// fake helper sends a level before each 100 ms frame.
	a.pump("the follow-up's audio", func() bool { return len(a.sess.Levels) >= 5 })
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "rewrite/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
	a.pump("the follow-up's end", func() bool { return a.sess.State.Ended() && a.answer.text == "Running late." })
	if a.answer.text != "Running late." || len(a.answer.turns) != 2 || !a.answer.open || !a.answer.conversation || len(a.pasted()) != 0 {
		t.Errorf("card %+v", a.answer)
	}
	// A follow-up answers in plain text, without a title (Voxt's).
	if v := a.cachedCard(); len(cardBubblesForTest(v)) != 4 || !cardBubblesForTest(v)[2].user || cardBubblesForTest(v)[2].text != "shorter" || cardBubblesForTest(v)[3].title != "" || cardBubblesForTest(v)[3].text != "Running late." || !v.CanFollowUp {
		t.Errorf("the conversation %+v", cardBubblesForTest(v))
	}
	msgs := chatMessages(chat.requests()[1])
	if len(msgs) != 4 || msgs[2][0] != "assistant" || !strings.Contains(msgs[2][1], "Sorry, I am running late.") || msgs[3][1] != "<instruction>\nshorter\n</instruction>" {
		t.Errorf("follow-up messages %q", msgs)
	}
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger})
	if a.answer.open {
		t.Error("Escape did not close the card")
	}
}

// TestStrictShortcuts: Rewrite started with its shortcut, then the
// Transcribe shortcut. By default it switches the recording to Transcribe
// (the Rewrite card's box closes), which goes on recording until the
// Transcribe shortcut stops it, and the words go in as a dictation; with
// Strict shortcuts it does nothing, and the session keeps recording until
// Rewrite's own shortcut stops it (#3823).
// TestSwitchToAskOpensTheBox: a dictation switched to Ask by Ask's
// shortcut opens the Rewrite card's input box for that session, as Ask's
// shortcut does at the start; Ask's next tap sends, and the answer shows
// in the card.
func TestSwitchToAskOpensTheBox(t *testing.T) {
	chat := &fakeChat{text: "Sorry, I am running late."}
	set, keys, _ := fileSetup(t, "write that I am late", chat)
	a := newSessionApp(t, "readonly,"+script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger)), func(s *settings.Settings) {
		set(s)
		s.Features.Transcribe.Enhance = false
	}, keys)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
	if a.box.open {
		t.Fatal("a dictation opened the box")
	}
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	press := func(binding string) {
		a.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
	}
	press("rewrite/0")
	a.pump("the switch", func() bool { return a.sess.Kind == store.KindRewrite })
	if !a.box.open || a.box.session != a.sess.ID || a.box.target.BundleID != a.sess.Target.BundleID || a.sess.State != session.Recording {
		t.Fatalf("after the switch: %s, box %+v", a.sess.State, a.box)
	}
	press("rewrite/0")
	a.pump("the answer", func() bool { return a.sess.State.Ended() && a.answer.open })
	if a.sess.State != session.Done || a.answer.text != "Sorry, I am running late." || a.sess.StartKind != store.KindTranscribe {
		t.Errorf("end %s %q, answer %q", a.sess.State, a.sess.Result, a.answer.text)
	}
}

func TestStrictShortcuts(t *testing.T) {
	for _, strict := range []bool{false, true} {
		t.Run(map[bool]string{false: "default", true: "strict"}[strict], func(t *testing.T) {
			chat := &fakeChat{text: "Sorry, I am running late."}
			if !strict {
				chat.text = "写我迟到了" // it ends as a translation
			}
			set, keys, _ := fileSetup(t, "write that I am late", chat)
			a := newSessionApp(t, "readonly,"+script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger)), func(s *settings.Settings) {
				set(s)
				s.Features.StrictShortcuts = strict
			}, keys)
			a.pump("the recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
			front := helpertest.Apps["com.tinyspeck.slackmacgap"]
			press := func(binding string) {
				a.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
			}
			if !strict {
				press("translate/0")
				a.pump("the switch", func() bool { return a.sess.Kind == store.KindTranslate })
				if a.sess.State != session.Recording || a.box.open {
					t.Fatalf("after the switch: %s, box open %t", a.sess.State, a.box.open)
				}
				press("transcribe/0")
				a.pump("the end", func() bool { return a.sess.State.Ended() })
				if a.sess.State != session.Done || a.sess.Kind != store.KindTranslate || a.sess.StartKind != store.KindRewrite {
					t.Errorf("end %s %s (started %s)", a.sess.Kind, a.sess.State, a.sess.StartKind)
				}
				return
			}
			press("transcribe/0")
			// Half a second of audio: a stop would have ended the recording by then.
			pressed := time.Now()
			a.pump("more audio", func() bool { return time.Since(pressed) > 500*time.Millisecond || a.sess.State != session.Recording })
			if a.sess.State != session.Recording || !a.sess.StoppedAt.IsZero() || a.sess.Kind != store.KindRewrite {
				t.Fatalf("the Transcribe shortcut acted: %s %s", a.sess.Kind, a.sess.State)
			}
			press("rewrite/0")
			a.pump("the stop", func() bool { return a.sess.State != session.Recording })
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if a.sess.State != session.Done || a.sess.Kind != store.KindRewrite {
				t.Errorf("end %s %s", a.sess.Kind, a.sess.State)
			}
		})
	}
}
