package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestRewriteOnlyTheUserSends: the shortcut a second time (or a hold let go,
// or the microphone turned off) ends the speech and polishes it, and nothing
// is asked. The words stay in the voice preview, typing goes on, the shortcut
// once more adds a paragraph, and Return or Send sends it all, also while the
// microphone is on. The same for a follow-up and beside an answer still being
// written.
func TestRewriteOnlyTheUserSends(t *testing.T) {
	self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
	const long = "A long answer, streamed in many small pieces, one after another."
	for _, tc := range []struct{ when, stop, send string }{
		{"first", "shortcut", "Send"},
		{"first", "hold", "Return"},
		{"first", "shortcut", "Command+Return"},
		{"follow-up", "shortcut", "Control+Return"},
		{"first", "microphone", "Send while speaking"},
		{"follow-up", "shortcut", "Send while speaking"},
		{"follow-up", "microphone", "Return while speaking"},
		{"being written", "shortcut", "Send"},
		{"being written", "microphone", "Send while speaking"},
	} {
		t.Run(strings.Join([]string{tc.when, tc.stop, tc.send}, ", "), func(t *testing.T) {
			chat := &fakeChat{texts: []string{long, "Kurz."}}
			before := 1
			var lines []string
			switch tc.when {
			case "first":
				chat, before = &fakeChat{text: "Kurz."}, 0
			case "being written":
				chat.chunkDelay = 100 * time.Millisecond
			}
			if before == 1 {
				lines = []string{hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, "finish", proto.PhaseTrigger)}
			}
			set, keys, tr := fileSetup(t, "make it shorter", chat)
			a := newSessionApp(t, script(t, lines...), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard, s.Features.Transcribe.Enhance = true, false
			}, keys)
			front := helpertest.Apps["com.tinyspeck.slackmacgap"]
			switch tc.when {
			case "follow-up":
				a.pump("the first answer", func() bool { return a.answer.open && !a.sess.State.Live() })
				front = self
			case "being written":
				a.pump("the first answer on its way", func() bool { return a.boxSent() && a.sess.CanStop() })
				a.box.ui.editorActive, a.box.ui.editorID = true, -1
				front = self
			}
			press := func(phase string) {
				a.hotkeyFired(proto.HotkeyEventParams{Binding: "rewrite/0", Phase: phase, Front: &front})
			}
			say := func(words string) {
				tr.setText(words)
				if tc.stop == "hold" {
					press(proto.PhaseDown)
				} else {
					press(proto.PhaseTrigger)
				}
				a.pump("recording", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
			}
			end := func(words string) {
				t.Helper()
				switch tc.stop {
				case "shortcut":
					press(proto.PhaseTrigger)
				case "hold":
					press(proto.PhaseUp)
				case "microphone":
					tt := hudTester(a.boxView, boxWinW, boxWinH)
					frames(tt)
					if err := tt.ClickControl("Turn off the microphone"); err != nil {
						t.Fatal(err)
					}
				}
				a.pump("the words", func() bool { return a.box.held == words && a.boxVoiceLine() == words })
				late := false
				time.AfterFunc(300*time.Millisecond, func() { a.post(func() { late = true }) })
				a.pump("a while", func() bool { return late })
				if n := len(chat.requests()); n != before {
					t.Fatalf("the end of the speech sent %d requests", n-before)
				}
			}
			say("in German")
			end("in German")
			a.typeNextInCard("Use this title: Umzug")
			want := "in German\nand formal"
			say("and formal")
			if a.boxVoiceLine() != "in German" && !strings.HasPrefix(a.boxVoiceLine(), "in German\n") {
				t.Errorf("saying more, the preview shows %q", a.boxVoiceLine())
			}
			if !strings.Contains(tc.send, "while speaking") {
				end(want)
			}
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt)
			if got := a.boxTextContent(); got != "Use this title: Umzug" {
				t.Fatalf("the field holds %q", got)
			}
			switch {
			case strings.HasPrefix(tc.send, "Send"):
				if err := tt.ClickControl("Send"); err != nil {
					t.Fatal(err)
				}
			case strings.HasSuffix(tc.send, "Return"):
				a.box.focusText = true
				frames(tt)
				tt.Key(map[string]ui.Modifiers{"Command+Return": ui.Cmd, "Control+Return": ui.Ctrl}[tc.send], ui.KeyEnter)
			default:
				tap(a, "finish", self)
			}
			a.pump("the answer", func() bool { return a.answer.open && a.answer.text == "Kurz." && !a.sess.State.Live() })
			last := lastUserOf(chat.requests()[len(chat.requests())-1])
			if n := len(chat.requests()); n != before+1 || !strings.Contains(last, want) || !strings.Contains(last, "Use this title: Umzug") {
				t.Errorf("%d requests, the last %q", n, last)
			}
			if a.box.held != "" || a.boxVoiceLive() || a.boxTextContent() != "" {
				t.Errorf("after the send the card still holds %q and %q", a.boxVoiceLine(), a.boxTextContent())
			}
			if before == 1 && len(a.answer.turns) != 2 {
				t.Errorf("%d turns", len(a.answer.turns))
			}
		})
	}
}

// TestRewriteCancelSayingMore: the cancel shortcut while a second paragraph
// is said drops that one only.
func TestRewriteCancelSayingMore(t *testing.T) {
	set, keys, tr := fileSetup(t, "", &fakeChat{text: "Kurz."})
	a := newSessionApp(t, script(t), set, keys)
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "in German")
	tap(a, "rewrite/0", front)
	a.pump("the words", func() bool { return a.box.held == "in German" })
	startSaying(a, tr, "rewrite/0", front, "no, wait")
	a.cancelSession()
	a.pump("the end", func() bool { return !a.sess.State.Live() })
	if !a.box.open || a.box.held != "in German" {
		t.Errorf("open %v, held %q", a.box.open, a.box.held)
	}
}

// TestRewriteSayMoreWhilePolishing: the shortcut pressed while the first
// words are still being polished records more once they are there.
func TestRewriteSayMoreWhilePolishing(t *testing.T) {
	set, keys, tr := fileSetup(t, "", &fakeChat{text: "Kurz."})
	a := newSessionApp(t, script(t), set, keys)
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "in German")
	tap(a, "rewrite/0", front)
	a.pump("the polishing", func() bool { return a.sess.State == session.Recognizing })
	tap(a, "rewrite/0", front)
	a.pump("the second recording", func() bool { return a.sess.State == session.Recording })
	tr.setText("and short")
	a.pump("audio", func() bool { return len(a.sess.Levels) >= 5 })
	tap(a, "rewrite/0", front)
	a.pump("both", func() bool { return strings.Contains(a.box.held, "short") })
	if a.box.held != "in German\nand short" {
		t.Errorf("held %q", a.box.held)
	}
}

// TestRewriteFailedSayMoreKeepsBothParagraphs: a send that failed after the
// second paragraph has both in its text, and Send again sends both.
func TestRewriteFailedSayMoreKeepsBothParagraphs(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, session: "s", held: "in German"}
	a.boxEnded(session.Snapshot{ID: "s", State: session.Failed, Raw: "in German\nand short", Problem: &session.Problem{Code: session.ProblemLLM}})
	if a.box.instruction != "in German\nand short" || a.box.held != "" {
		t.Errorf("kept %q and %q", a.box.instruction, a.box.held)
	}
}
