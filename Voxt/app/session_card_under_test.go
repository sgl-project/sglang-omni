package main

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// An external dictation beside an open Rewrite card keeps the card, its
// turns and its saved conversation reference; the dictation goes to the
// app in front. Cards from different apps, sessions and backgrounds.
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

func TestTranscribeKeepsRewriteSessions(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "Docs", "two", "Plan", "three"}}
	a, tr := keptApp(t, t.TempDir(), "switch=com.apple.TextEdit,"+boxScript(t), chat, "summarize", true)
	a.pump("first title", func() bool { return a.slots[0].title == "Docs" })
	a.newSession()
	rewriteSaid(t, a, tr, textEditApp, "plan", "two")
	a.pump("second title", func() bool { return a.slots[1].title == "Plan" })
	rewriteSaid(t, a, tr, textEditApp, "shorter", "three")
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	conversation := a.answer.conv
	a.pump("saved conversation", func() bool { return strings.Contains(savedDoc(t, a), conversation) })
	saved := a.sessionsSaved
	check := func(when string) {
		t.Helper()
		view := a.boxViewState()
		if !a.box.shown || view.Card == nil || cardTextForTest(*view.Card) != "three" || len(a.answer.turns) != 2 || a.answer.turns[0].Answer.Content != "two" || a.answer.conv != conversation || a.sessionsSaved != saved {
			t.Fatalf("%s: shown=%v turns=%d saved=%s, want %s", when, a.box.shown, len(a.answer.turns), a.sessionsSaved, saved)
		}
	}
	startSaying(a, tr, "transcribe/0", textEditApp, "dictated")
	check("recording")
	tap(a, "transcribe/0", textEditApp)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "dictated" || p[0].TargetPID != textEditApp.PID {
		t.Fatalf("pasted %+v", p)
	}
	check("after dictation")
	tap(a, "session-1", textEditApp)
	slackCardBack(t, a, "first tab")
	tap(a, "session-2", textEditApp)
	check("back in the second tab")
}

// The notice of a transcription beside a streaming card (nothing heard)
// shows in the pill's window, beside the card.
func TestCardStaysAfterTranscribeNotice(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, id: "answer", text: "Original answer"}
	a.overlaySync()
	a.showNotice(sessionNotice{text: "Notice", over: true})
	if a.overlayModeNow() != ovAnswer || a.cachedCard().Message != "Notice" {
		t.Fatal("notice replaced the card")
	}
	a.closeNotice()
	if a.overlayModeNow() != ovAnswer || a.cachedCard().Message != "" || a.answer.text != "Original answer" {
		t.Fatal("notice changed the answer")
	}
}

// The Rewrite shortcut in another app is a new conversation, in a new
// tab of the open Rewrite window: the window stays open, and with
// sessions on the old tab keeps its card to switch back to.
func TestRewriteElsewhereIsNewConversation(t *testing.T) {
	for _, sessions := range []bool{false, true} {
		t.Run("sessions="+strconv.FormatBool(sessions), func(t *testing.T) {
			chat := &fakeChat{texts: []string{"one", "two"}}
			a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
			if sessions {
				sessionsOn(a)
			}
			n := newNativeBoxWindows(t, a)
			boxNativeSync(a)
			boxWin := a.box.win
			w := boxWin.(*fakeBoxDropWindow)
			madeBefore := len(n.made)
			first, conv := a.slot, a.answer.conv

			selectNow(t, path, chatB)
			startSaying(a, tr, "rewrite/0", textEditApp, "translate this")
			boxNativeSync(a)
			if a.answer.open || a.under.open {
				t.Fatalf("recording: card open=%v under=%v", a.answer.open, a.under.open)
			}
			if !a.box.open || a.box.win != boxWin || w.destroyed || len(n.made) != madeBefore {
				t.Fatalf("recording closed the box window: open %v sameWin %v destroyed %v made %d (was %d)",
					a.box.open, a.box.win == boxWin, w.destroyed, len(n.made), madeBefore)
			}
			tap(a, "rewrite/0", textEditApp)
			a.pump("the end", func() bool { return a.sess.State.Ended() && a.answer.text == "two" })
			boxNativeSync(a)
			if msgs := chatMessages(chat.requests()[1]); len(msgs) != 2 || a.answer.target.Name != "TextEdit" || len(a.answer.turns) != 1 || a.answer.turns[0].Selection != chatB {
				t.Fatalf("%d messages (want 2: no Slack turns), card target=%s turns=%d, selection %q", len(msgs), a.answer.target.Name, len(a.answer.turns), a.answer.turns[0].Selection)
			}
			if !a.box.open || a.box.win != boxWin || w.destroyed || len(n.made) != madeBefore {
				t.Fatalf("answer closed the box window: open %v sameWin %v destroyed %v made %d (was %d)",
					a.box.open, a.box.win == boxWin, w.destroyed, len(n.made), madeBefore)
			}
			if sessions {
				oldIdx := a.slotIndex(first)
				if len(a.slots) != 2 || a.slot == first || oldIdx < 0 || a.slots[oldIdx].answer.text != "one" {
					t.Fatalf("old tab lost: slots %d, current %d (was %d), old answer %+v", len(a.slots), a.slot, first, a.slots[oldIdx])
				}
				second := a.slot
				a.switchSession(first)
				if !a.answer.open || a.answer.text != "one" || a.answer.conv != conv || !a.boxAnswered() {
					t.Fatalf("back on old tab: card %+v, boxAnswered %v", a.answer, a.boxAnswered())
				}
				a.switchSession(second)
				if a.slot != second || !a.answer.open || a.answer.text != "two" || !a.box.open {
					t.Fatalf("back on new tab: slot %d card %+v box %v", a.slot, a.answer, a.box.open)
				}
			}
			a.closeAnswer() // Esc
			if a.answer.open || a.under.open {
				t.Fatalf("after Esc: card %q open=%v under=%v", a.answer.text, a.answer.open, a.under.open)
			}
		})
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
