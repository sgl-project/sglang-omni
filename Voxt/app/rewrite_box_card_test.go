package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestBoxStopBeforeAWord: the stop square shows as soon as the card's
// instruction is sent; pressed before the answer has a word it withdraws
// the request, and the card comes back as it was sent (the instruction,
// the selection), with no error, to change and send again.
func TestBoxStopBeforeAWord(t *testing.T) {
	chat := &fakeChat{text: "Shorter.", delay: 5 * time.Second}
	a := newBoxApp(t, boxScript(t), chat)
	asked := make(chan struct{}, 1)
	chat.onRequest = func() { asked <- struct{}{} }
	go func() {
		<-asked
		a.postQueue(func() {
			if v := a.boxViewState(); !v.Stoppable {
				t.Errorf("sent, no stop square: %+v", a.sess)
			}
			a.boxActions().stop()
		})
	}()
	a.pump("the withdrawn send", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Cancelled {
		t.Fatalf("the send ended %s", a.sess.State)
	}
	a.pump("the card back", func() bool { return a.box.unsent == "" })
	v := a.boxViewState()
	if !a.box.open || !a.box.shown || a.box.instruction != "make it shorter" || v.Selection != "the selected text" || a.box.err != "" || v.Stoppable {
		t.Fatalf("the card after the stop: open %v shown %v instruction %q selection %q error %q stoppable %v",
			a.box.open, a.box.shown, a.box.instruction, v.Selection, a.box.err, v.Stoppable)
	}
	if !v.CanSend {
		t.Error("the withdrawn instruction cannot be sent again")
	}
}

// TestBoxIconSwitchesMode: while the card's recording can switch, the
// header's icon is the mode chip: a click is Tab, the recording
// goes on as the next feature and the card gives way.
func TestBoxIconSwitchesMode(t *testing.T) {
	a := newBoxApp(t, script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger)), &fakeChat{text: "Shorter."})
	a.pump("the recording", func() bool { return a.sess.State == session.Recording && a.box.open })
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	click(t, tt, "Switch mode")
	a.pump("the switch", func() bool { return a.sess.Kind != store.KindRewrite })
	if a.sess.State != session.Recording || a.box.open {
		t.Fatalf("after the switch: %s as %s, box open %v", a.sess.State, a.sess.Kind, a.box.open)
	}
}

// TestBoxTryAgain: a send that failed leaves the card with its reason
// and Try again in the header, which sends it again; the retry's answer
// shows in the card.
func TestBoxTryAgain(t *testing.T) {
	chat := &fakeChat{text: "Shorter.", status: 400}
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the failure", func() bool { return a.sess.State == session.Failed && a.box.shown })
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	if !a.boxViewState().CanRetry {
		t.Fatalf("no Try again after the failure: %q", firstTexts(tt))
	}
	chat.mu.Lock()
	chat.status = 0
	chat.mu.Unlock()
	click(t, tt, "Try again")
	a.pump("the retry's answer", func() bool { return a.answer.open && a.answer.text == "Shorter." })
	if a.boxViewState().CanRetry {
		t.Error("Try again stayed after the retry")
	}
}

// TestBoxQuoteSaysTheApp: under the selection's quote, in grey, the app
// it is from (the box's target) and its length, "From Slack, 2 words";
// with no app, "Selected text, 2 words".
func TestBoxQuoteSaysTheApp(t *testing.T) {
	for _, tc := range []struct {
		target proto.App
		want   string
	}{
		{proto.App{PID: 42, BundleID: "com.tinyspeck.slackmacgap", Name: "Slack"}, "From Slack, 2 words"},
		{proto.App{}, "Selected text, 2 words"},
	} {
		a, _, _ := newTestApp(t)
		a.box = rewriteBox{open: true, shown: true, session: "v1", target: tc.target}
		snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Selection: "hello there"})
		tt := hudTester(a.boxView, boxWinW, boxWinH)
		frames(tt)
		if !hasExact(tt, tc.want) {
			t.Errorf("want %q: %q", tc.want, firstTexts(tt))
		}
	}
}
