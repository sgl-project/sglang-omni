package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// A new session closes the answer card it does not follow up (#5577): one card at a time. It used to wait under the new session and
// come back (#4013), and stay for a Transcribe (wall 116). An answer
// still streaming keeps its card, and the session's pill shows in its own
// window beside it. The card is from Slack (rewriteSelecting); the user
// goes on in TextEdit.

var textEditApp = helpertest.Apps["com.apple.TextEdit"]

// tap presses binding once, app in front.
func tap(a *sessionApp, binding string, front proto.App) {
	a.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
}

// startSaying taps binding in app and waits until the new session records said.
func startSaying(a *sessionApp, tr *fakeTranscriptions, binding string, app proto.App, said string) {
	tr.setText(said)
	first := a.sess.ID
	tap(a, binding, app)
	a.pump("recording", func() bool {
		// !Before, not After: Windows's coarse clock can give the shortcut
		// and the first audio the same timestamp.
		return a.sess.ID != first && a.sess.State == session.Recording && !a.sess.HeardAt.Before(a.sess.StartedAt)
	})
	a.pump("audio", func() bool { return len(a.sess.Levels) >= 5 })
}

// rewriteSaid is one Rewrite (or follow-up) in app by the shortcut, its answer answer.
func rewriteSaid(t *testing.T, a *sessionApp, tr *fakeTranscriptions, app proto.App, said, answer string) {
	t.Helper()
	startSaying(a, tr, "rewrite/0", app, said)
	tap(a, "rewrite/0", app)
	a.pump("the end", func() bool { return a.sess.State.Ended() && a.answer.text == answer })
}

// slackCardBack checks that Slack's card shows, as it was.
func slackCardBack(t *testing.T, a *sessionApp, when string) {
	t.Helper()
	if c := a.answer; !c.open || c.target.Name != "Slack" || c.text != "one" || len(c.turns) != 1 || a.under.open || a.overlayModeNow() != ovAnswer {
		t.Fatalf("%s: card open=%v target=%s text=%q turns=%d, under=%v, mode=%s", when, c.open, c.target.Name, c.text, len(c.turns), a.under.open, a.overlayModeNow())
	}
}

// A transcription in another app closes the card (it used to stay, wall
// 116); it does not come back after.
func TestTranscribeClosesTheCard(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	startSaying(a, tr, "transcribe/0", textEditApp, "dictated")
	if a.answer.open || a.box.open || a.under.open {
		t.Fatalf("recording: card open=%v box=%v under=%v", a.answer.open, a.box.open, a.under.open)
	}
	tap(a, "transcribe/0", textEditApp)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.answer.open || a.under.open {
		t.Fatalf("after the transcription: card open=%v under=%v", a.answer.open, a.under.open)
	}
	if p := a.pasted(); len(p) != 1 {
		t.Fatalf("pasted %+v", p)
	}
}

// The notice of a transcription beside a streaming card (nothing heard)
// shows in the pill's window, beside the card.
func TestCardStaysAfterTranscribeNotice(t *testing.T) {
	a, tr := streamingCard(t, false)
	frame := a.ov.frame
	tr.setText("")
	first := a.sess.ID
	tap(a, "transcribe/0", textEditApp)
	a.pump("recording", func() bool { return a.sess.ID != first && a.sess.State == session.Recording })
	a.pump("audio", func() bool { return len(a.sess.Levels) >= 5 })
	tap(a, "transcribe/0", textEditApp)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.notice == nil || a.overlayModeNow() != ovAnswer || a.bgID == "" || a.pill.mode != ovNotice || a.ov.frame != frame {
		t.Fatalf("notice=%+v mode=%s pill=%s bg=%q frame=%v (was %v): want the notice beside the unmoved card",
			a.notice, a.overlayModeNow(), a.pill.mode, a.bgID, a.ov.frame, frame)
	}
	a.closeNotice()
	if a.pill.shown {
		t.Fatalf("the pill window stayed after the notice: %s", a.pill.mode)
	}
}

// The Rewrite shortcut in another app is a new conversation; Slack's card
// closes and does not come back when the new card is closed.
func TestRewriteElsewhereIsNewConversation(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	selectNow(t, path, chatB)
	startSaying(a, tr, "rewrite/0", textEditApp, "translate this")
	if a.answer.open || a.under.open {
		t.Fatalf("recording: card open=%v under=%v", a.answer.open, a.under.open)
	}
	tap(a, "rewrite/0", textEditApp)
	a.pump("the end", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	if msgs := chatMessages(chat.requests()[1]); len(msgs) != 2 || a.answer.target.Name != "TextEdit" || len(a.answer.turns) != 1 {
		t.Fatalf("%d messages (want 2: no Slack turns), card target=%s turns=%d", len(msgs), a.answer.target.Name, len(a.answer.turns))
	}
	a.closeAnswer() // Esc
	if a.answer.open || a.under.open {
		t.Fatalf("after Esc: card %q open=%v under=%v", a.answer.text, a.answer.open, a.under.open)
	}
}

// The card's Continue still follows up from another app, with what is selected there.
func TestContinueElsewhereFollowsUp(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two"}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	selectNow(t, path, chatB)
	a.front = textEditApp
	a.recordFollowUp(t, tr, "shorter")
	a.pump("the end", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
	msgs := chatMessages(chat.requests()[1])
	newSelection := "<selected_text>\n" + chatB + "\n</selected_text>\n\n<instruction>\nshorter\n</instruction>"
	if len(msgs) != 4 || msgs[3][1] != newSelection || len(a.answer.turns) != 2 || a.answer.target.Name != "Slack" || a.answer.turns[1].Selection != chatB {
		t.Fatalf("%d messages, turns=%d target=%s, turn 2 selection %q", len(msgs), len(a.answer.turns), a.answer.target.Name, a.answer.turns[1].Selection)
	}
	data, err := os.ReadFile(path + ".log")
	if err != nil {
		t.Fatal(err)
	}
	var reads []proto.SelectionParams
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		var read proto.SelectionParams
		if err := json.Unmarshal([]byte(line), &read); err != nil {
			t.Fatal(err)
		}
		reads = append(reads, read)
	}
	if len(reads) != 2 || reads[1].PID != textEditApp.PID {
		t.Fatalf("Continue in TextEdit (pid %d) made selection reads %+v", textEditApp.PID, reads)
	}
}

func TestResurfaceWaitsForBackground(t *testing.T) {
	a := &app{under: answerCard{open: true}, bgID: "bg", bgSess: session.Snapshot{State: session.Composing}}
	if a.resurface() {
		t.Fatal("the old card returned while the background answer still streamed")
	}
	a.bgSess.State = session.Done
	if !a.resurface() {
		t.Fatal("the old card did not return after the background answer ended")
	}
}

// History keeps each entry's conversation: a follow-up has its first
// session's ID, a new conversation its own.
func TestHistoryConversation(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "two", "three"}}
	a, tr, _ := rewriteSelecting(t, chat, chatA, "summarize")
	rewriteSaid(t, a, tr, a.answer.target, "shorter", "two")
	a.closeAnswer()
	rewriteSaid(t, a, tr, textEditApp, "decline politely", "three")
	a.pump("history", func() bool { return len(a.history()) == 3 })
	conv, id := map[string]string{}, map[string]string{}
	for _, e := range a.history() {
		conv[e.PromptText], id[e.PromptText] = e.Conversation, e.ID
	}
	first := id["summarize"]
	if first == "" || conv["summarize"] != first || conv["shorter"] != first || conv["decline politely"] != id["decline politely"] || id["decline politely"] == first {
		t.Fatalf("conversations %v, ids %v", conv, id)
	}
}
