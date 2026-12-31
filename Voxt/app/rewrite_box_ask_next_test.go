package main

import (
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestRewriteShortcutAsksDuringTheAnswer: the Rewrite shortcut in the card
// while its answer is written records the next instruction, and the answer
// goes on meanwhile. Pressed again, the recording ends; sent, what was said
// goes with the typed text: an answer still being written stops there, one without a
// word yet is asked again with both, and a finished one is followed up.
func TestRewriteShortcutAsksDuringTheAnswer(t *testing.T) {
	const long = "A long answer, streamed in many small pieces, one after another, for quite a while."
	for _, c := range []struct {
		name  string
		chat  *fakeChat
		ready func(*sessionApp) bool // when the shortcut is pressed
		done  func(*sessionApp) bool // when it is pressed again
		turns int
	}{
		{"being written", &fakeChat{texts: []string{long, "Kurz."}, chunkDelay: 150 * time.Millisecond},
			func(a *sessionApp) bool { return a.sess.CanStop() }, func(*sessionApp) bool { return true }, 2},
		{"no word yet", &fakeChat{texts: []string{long, "Kurz."}, delay: 3 * time.Second},
			func(*sessionApp) bool { return true }, func(*sessionApp) bool { return true }, 1},
		{"finished meanwhile", &fakeChat{texts: []string{"Short.", "Kurz."}, delay: 900 * time.Millisecond},
			func(*sessionApp) bool { return true }, func(a *sessionApp) bool { return a.bgID == "" }, 2},
	} {
		for _, end := range []string{"shortcut", "send"} {
			t.Run(c.name+", "+end, func(t *testing.T) {
				c.chat = &fakeChat{texts: c.chat.texts, delay: c.chat.delay, chunkDelay: c.chat.chunkDelay}
				set, keys, tr := fileSetup(t, "make it shorter", c.chat)
				a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
					set(s)
					s.Features.Rewrite.ShowCard, s.Features.Transcribe.Enhance = true, false
				}, keys)
				a.pump("the answer on its way", func() bool { return a.boxSent() && len(c.chat.requests()) == 1 && c.ready(a) })
				asked := a.sess.ID
				a.box.ui.editorActive, a.box.ui.editorID = true, -1
				self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
				startSaying(a, tr, "rewrite/0", self, "in German")
				if a.sess.ID == asked || a.sess.ID != a.boxDictationID || !a.box.open || a.bgID != asked && a.bgID != "" {
					t.Fatalf("not listening beside the answer: session %q, dictation %q, background %q", a.sess.ID, a.boxDictationID, a.bgID)
				}
				a.sess.Partial = "in German" // the fake gives its text at the end only
				tt := hudTester(a.boxView, boxWinW, boxWinH)
				frames(tt)
				for _, label := range []string{"in German", "Stop", "Send"} {
					if _, ok := tt.Find(label); !ok {
						t.Fatalf("no %q while speaking beside the answer: %q", label, firstTexts(tt))
					}
				}
				a.typeNextInCard("Use this title: Umzug")
				a.pump("the time to press again", func() bool { return c.done(a) })
				if end == "send" {
					a.boxSend()
				} else {
					tap(a, "rewrite/0", self)
					a.pump("the words", func() bool { return a.box.held == "in German" })
					a.boxSendNow()
				}
				a.pump("the second answer", func() bool { return a.answer.open && a.answer.text == "Kurz." && !a.sess.State.Live() })
				if n := len(c.chat.requests()); n != 2 {
					t.Fatalf("%d requests, want 2", n)
				}
				last := lastUserOf(c.chat.requests()[1])
				if !strings.Contains(last, "Use this title: Umzug") || !strings.Contains(last, "in German") {
					t.Errorf("sent %q", last)
				}
				if c.turns == 1 && !strings.Contains(last, "make it shorter") {
					t.Errorf("the instruction without an answer is lost: %q", last)
				}
				if len(a.answer.turns) != c.turns || a.box.text != "" || a.sess.State != session.Done {
					t.Errorf("%d turns, want %d; the field holds %q", len(a.answer.turns), c.turns, a.box.text)
				}
			})
		}
	}
}

// TestRewriteSendBesideSpeechWithoutWords: Send while the next instruction
// is said sends the typed text also when no word was heard. Speech that was
// lost or cancelled sends nothing: the text stays, to send with or without it.
func TestRewriteSendBesideSpeechWithoutWords(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		stop func(*sessionApp)
		sent bool
	}{
		{"nothing heard", nil, func(a *sessionApp) { a.boxSendNow() }, true},
		{"recognition fails", errors.New("no connection"), func(a *sessionApp) { a.boxSendNow() }, false},
		{"cancelled", nil, func(a *sessionApp) { a.boxSendNow(); a.cancelSession() }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces, one after another.", "Kurz."}, chunkDelay: 100 * time.Millisecond}
			set, keys, tr := fileSetup(t, "make it shorter", chat)
			a := newSessionApp(t, boxScript(t), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard, s.Features.Transcribe.Enhance = true, false
			}, keys)
			a.pump("the answer on its way", func() bool { return a.boxSent() && a.sess.CanStop() })
			a.box.ui.editorActive, a.box.ui.editorID = true, -1
			startSaying(a, tr, "rewrite/0", proto.App{BundleID: selfBundleID, Name: "Voxt"}, "")
			tr.mu.Lock()
			tr.err = tc.err
			tr.mu.Unlock()
			said := a.sess.ID
			a.typeNextInCard("in German")
			tc.stop(a)
			if tc.sent {
				a.pump("the second answer", func() bool { return a.answer.open && a.answer.text == "Kurz." && !a.sess.State.Live() })
				if last := lastUserOf(chat.requests()[1]); !strings.Contains(last, "in German") || a.boxTextContent() != "" {
					t.Errorf("sent %q, the field holds %q", last, a.boxTextContent())
				}
				return
			}
			a.pump("the first answer", func() bool { return a.boxDictationID != said && a.bgID == "" && a.answer.open && !a.sess.State.Live() })
			if n := len(chat.requests()); n != 1 || a.boxTextContent() != "in German" || a.boxAskSend {
				t.Errorf("%d requests, the field holds %q", n, a.boxTextContent())
			}
		})
	}
}
