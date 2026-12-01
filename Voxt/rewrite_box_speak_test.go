package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteCardDictationKeysSpeakTheNextInstruction: in the Rewrite card
// holding an answer, Transcribe's and Note's shortcuts record the next
// instruction and their next press sends it, as Rewrite's does. They used
// to dictate into the card's input, which waited for Enter, so only the
// first instruction could be spoken.
func TestRewriteCardDictationKeysSpeakTheNextInstruction(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two", "three"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
	for i, c := range []struct{ binding, said, answer string }{
		{"transcribe/0", "shorter", "two"},
		{"note", "in French", "three"},
	} {
		if !a.boxHoldsCard(ovAnswer) {
			t.Fatalf("turn %d: the answer is not in the Rewrite card", i+2)
		}
		startSaying(a, tr, c.binding, self, c.said)
		if a.sess.Kind != store.KindRewrite || a.followUp != a.answer.id {
			t.Fatalf("%s in the Rewrite card: a %s session, follow-up %q of card %q", c.binding, a.sess.Kind, a.followUp, a.answer.id)
		}
		tap(a, c.binding, self)
		a.pump("the answer", func() bool { return a.sess.State.Ended() && a.answer.text == c.answer })
		if n := len(a.answer.turns); n != i+2 || a.answer.turns[n-1].Instruction != c.said {
			t.Fatalf("%s: turns %+v", c.binding, a.answer.turns)
		}
	}
}

// TestRewriteCardSpeakButton: once an answer is in, the Rewrite card shows
// Speak with the Rewrite shortcut beside it, and Speak records the next
// instruction there. The card showed only the text input, so the next
// instruction could not be spoken without knowing the shortcut.
func TestRewriteCardSpeakButton(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	v := a.boxViewState()
	if !v.CanSpeak || v.SpeakKeys == "" {
		t.Fatalf("the Rewrite card with an answer: speak %v, keys %q", v.CanSpeak, v.SpeakKeys)
	}
	tr.setText("shorter")
	a.boxActions().speak()
	a.pump("recording", func() bool { return a.sess.State == session.Recording && a.followUp == a.answer.id })
	if v := a.boxViewState(); v.CanSpeak || !v.CanSend {
		t.Fatalf("recording: speak %v, send %v", v.CanSpeak, v.CanSend)
	}
	a.pump("audio", func() bool { return len(a.sess.Levels) >= 5 })
	a.boxActions().send()
	a.pump("the answer", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	if n := len(a.answer.turns); n != 2 || a.answer.turns[1].Instruction != "shorter" {
		t.Fatalf("turns %+v", a.answer.turns)
	}
}

// TestRewriteCardKeepsOneLayout: the Rewrite card is one chat face from
// the first instruction to the last. The header always holds Insert, Copy
// and Close, and the composer at the foot always holds Add, the
// microphone and Send, each in the same place, inside the card, and the
// size button sits in the header, clear of Send. Send and
// the live wave used to move into the header while it listened, Insert
// and Copy came and went, the foot's key hints and Speak overflowed, and
// Send ran into the size button in the corner.
func TestRewriteCardKeepsOneLayout(t *testing.T) {
	type place struct{ add, mic, send, insert, copy, close ui.Rect }
	measure := func(t *testing.T, view func(*ui.Context), mic string) place {
		t.Helper()
		tt := hudTester(view, boxWinW, boxWinH)
		frames(tt)
		var p place
		for _, f := range []struct {
			label string
			at    *ui.Rect
		}{{"Add", &p.add}, {mic, &p.mic}, {"Send", &p.send}, {"Insert", &p.insert}, {"Copy", &p.copy}, {"Close", &p.close}} {
			r, ok := tt.Find(f.label)
			if !ok {
				t.Fatalf("%q is missing from %q", f.label, firstTexts(tt))
			}
			if r.X+r.W > boxWinW-layout.Pad {
				t.Fatalf("%q runs out of the card: %+v", f.label, r)
			}
			*f.at = r
		}
		if _, ok := tt.Find("Make the card larger"); ok {
			t.Fatal("the header still has a size button: the card resizes from its edges")
		}
		for _, gone := range []string{"Enter", "Esc"} {
			if hasExact(tt, gone) {
				t.Fatalf("the foot still spells out %q: %q", gone, firstTexts(tt))
			}
		}
		return p
	}

	first, _, _ := newTestApp(t)
	first.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1"}
	snap(first, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Selection: "source"})
	listening := measure(t, first.boxView, "Stop and send")

	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	answered := measure(t, a.boxView, "Speak")
	tr.setText("shorter")
	a.boxActions().speak()
	a.pump("recording", func() bool { return a.sess.State == session.Recording })
	again := measure(t, a.boxView, "Stop and send")

	for name, p := range map[string]place{"with an answer": answered, "listening again": again} {
		if p.add.X != listening.add.X || p.mic.X != listening.mic.X || p.send.X != listening.send.X ||
			p.insert.X != listening.insert.X || p.copy.X != listening.copy.X || p.close.X != listening.close.X {
			t.Errorf("%s the controls moved: %+v, first instruction %+v", name, p, listening)
		}
	}
}

// TestRewriteCardFirstAnswerIsAChat: the first answer in the Rewrite card
// shows under the instruction that asked for it, as each later turn does.
// It showed as bare text until a follow-up started, then turned into
// bubbles.
func TestRewriteCardFirstAnswerIsAChat(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	if !hasExact(tt, "summarize") || !hasExact(tt, "one") {
		t.Fatalf("the first answer is not shown under its instruction: %q", firstTexts(tt))
	}
}

// TestRewriteCardWaitsForTheBackgroundAnswer: while another session's
// answer still streams in the background, the Rewrite card's Speak and
// Send are off, as the follow-up they start would be refused. Speak
// stayed on and did nothing when pressed.
func TestRewriteCardWaitsForTheBackgroundAnswer(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	a.box.text = "shorter"
	a.bgID, a.bgSess = "bg", session.Snapshot{State: session.Composing}
	if v := a.boxViewState(); v.CanSpeak || v.CanSend {
		t.Fatalf("an answer streams in the background: speak %v, send %v", v.CanSpeak, v.CanSend)
	}
	a.bgSess.State = session.Done
	if v := a.boxViewState(); !v.CanSpeak || !v.CanSend {
		t.Fatalf("the background answer is done: speak %v, send %v", v.CanSpeak, v.CanSend)
	}
}

// TestRewriteCardTypedFollowUpSendsOnce: a follow-up typed into the
// Rewrite card leaves the input empty once sent. The input's own copy of
// the text was written back at the end of the frame, so the words stayed,
// Send stayed on, and a second press sent the same turn again.
func TestRewriteCardTypedFollowUpSendsOnce(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two", "three"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	tt.Type("shorter")
	frames(tt)
	if err := tt.ClickControl("Send"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if a.box.text != "" || a.box.ui.text != "" {
		t.Fatalf("after Send the input holds %q (box) %q (editor)", a.box.text, a.box.ui.text)
	}
	a.pump("the answer", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	frames(tt)
	if v := a.boxViewState(); v.CanSend || a.box.text != "" {
		t.Fatalf("after the answer: send %v, text %q", v.CanSend, a.box.text)
	}
	if n := len(chat.requests()); n != 2 {
		t.Fatalf("%d requests, want 2", n)
	}
}

// TestRewriteCardTypedFollowUpReadsNativeInputBeforeEnter: native text
// and Enter are queued in that order before the view republishes the draft.
// The view injects Enter while the text event settles, without writing
// bound state directly.
func TestRewriteCardTypedFollowUpReadsNativeInputBeforeEnter(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	var tt *ui.Tester
	inject := false
	view := func(context *ui.Context) {
		if inject {
			inject = false
			tt.Key(0, ui.KeyEnter)
		}
		rewriteBoxView(context, a.boxViewState(), a.boxActions(), &a.box.ui)
	}
	tt = hudTester(view, boxWinW, boxWinH)
	frames(tt)
	tt.Type("shorter")
	frames(tt)
	inject = true
	tt.Type(" please")
	frames(tt)
	if a.box.text != "" || a.box.ui.text != "" {
		t.Fatalf("after Enter the input holds %q (box) %q (editor)", a.box.text, a.box.ui.text)
	}
	a.pump("the follow-up", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	if got := a.answer.turns[len(a.answer.turns)-1].Instruction; got != "shorter please" {
		t.Fatalf("the follow-up is %q, want %q", got, "shorter please")
	}
	if n := len(chat.requests()); n != 2 {
		t.Fatalf("%d requests, want 2", n)
	}
}

// TestRewriteCardTypedFollowUpSyncsNativeInputAfterEnter: input that lands
// after Enter but before the next view starts must not include the sent turn.
func TestRewriteCardTypedFollowUpSyncsNativeInputAfterEnter(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two", "three"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	actions := a.boxActions()
	send := actions.send
	inject := false
	actions.send = func() {
		send()
		inject = true
	}
	var tt *ui.Tester
	view := func(context *ui.Context) {
		if inject {
			inject = false
			tt.Type(" please")
		}
		rewriteBoxView(context, a.boxViewState(), actions, &a.box.ui)
	}
	tt = hudTester(view, boxWinW, boxWinH)
	frames(tt)
	tt.Type("shorter")
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if a.box.text != " please" || a.box.ui.text != " please" {
		t.Fatalf("after Enter and typing, input holds %q (box) %q (editor)", a.box.text, a.box.ui.text)
	}
	a.pump("the first follow-up", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	a.pump("the second follow-up", func() bool { return a.sess.State.Ended() && a.answer.text == "three" })
	if got := a.answer.turns[len(a.answer.turns)-1].Instruction; got != "please" {
		t.Fatalf("the second follow-up is %q, want only the new text", got)
	}
	if n := len(chat.requests()); n != 3 {
		t.Fatalf("%d requests, want 3", n)
	}
}

// TestRewriteCardFailedTypedFollowUpKeepsComposer: a failed typed follow-up
// returns to the composer, where the user can edit it before sending again.
func TestRewriteCardFailedTypedFollowUpKeepsComposer(t *testing.T) {
	for _, enter := range []bool{false, true} {
		name := "Send"
		if enter {
			name = "Enter"
		}
		t.Run(name, func(t *testing.T) {
			chat := &fakeChat{texts: []string{"one"}}
			a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt)
			tt.Type("original idea")
			frames(tt)
			chat.set("", 401)
			if enter {
				tt.Key(0, ui.KeyEnter)
			} else if err := tt.ClickControl("Send"); err != nil {
				t.Fatal(err)
			}
			a.pump("the failed follow-up", func() bool { return a.sess.State == session.Failed && a.box.err != "" })
			frames(tt)
			if got := a.boxViewState().Text; got != "original idea" {
				t.Fatalf("the failed follow-up left the composer with %q", got)
			}
			if got := a.box.ui.text; got != "original idea" {
				t.Fatalf("the native editor holds %q after the failure", got)
			}

			chat.set("two", 0)
			a.boxActions().textChanged("changed my mind")
			a.boxSend()
			a.pump("the edited follow-up", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
			if got := a.answer.turns[len(a.answer.turns)-1].Instruction; got != "changed my mind" {
				t.Fatalf("the edited follow-up sent %q", got)
			}
		})
	}
}

// TestRewriteCardFailedTypedFollowUpSendsVisibleDraft: text typed while a
// follow-up runs must not hide the failed instruction behind the next Send.
func TestRewriteCardFailedTypedFollowUpSendsVisibleDraft(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}, delay: 800 * time.Millisecond}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	first := a.sess.ID
	chat.set("", 401)
	a.boxActions().textChanged("original idea")
	a.boxSend()
	a.pump("the follow-up request", func() bool {
		return len(chat.requests()) == 2 && a.sess.ID != first && a.sess.State.Live()
	})
	a.boxActions().textChanged("extra")
	a.pump("the failed follow-up", func() bool { return a.sess.ID != first && a.sess.State == session.Failed })

	chat.set("two", 0)
	a.boxActions().textChanged("changed my mind")
	a.boxSend()
	a.pump("the edited follow-up", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	if got := a.answer.turns[len(a.answer.turns)-1].Instruction; got != "changed my mind" {
		t.Fatalf("the edited follow-up sent %q instead of the visible draft", got)
	}
}
