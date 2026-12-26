package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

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
