package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestAskQuotesTextSelectedMeanwhile: text the user selects in another app
// while the Ask card records, or waits under its answer, is quoted in the
// card and goes with the question; one taken out of the card stays out while
// it is still selected.
func TestAskQuotesTextSelectedMeanwhile(t *testing.T) {
	file := filepath.Join(t.TempDir(), "selected")
	choose := func(text string) {
		if err := os.WriteFile(file, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	chat := &fakeChat{text: "Shorter."}
	set, keys, _ := fileSetup(t, "make it shorter", chat)
	a := newSessionApp(t, helpertest.Opt("selection-file", file)+","+script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger)), set, keys)
	a.pump("the recording", func() bool { return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection })
	notes := proto.App{PID: 77, BundleID: "com.apple.Notes", Name: "Notes"}
	look := func() { a.front = notes; a.boxLook() }

	choose("the plan for spring")
	a.postQueue(look)
	a.pump("the quote", func() bool { return a.boxViewState().Selection == "the plan for spring" })
	if got := a.boxViewState().SelectionAppName; got != "Notes" {
		t.Errorf("the quote is from %q", got)
	}
	a.speak()
	a.postQueue(func() { a.boxShortcutStop(notes) })
	a.pump("the words", func() bool { return a.box.held != "" })
	a.postQueue(a.boxSend)
	a.pump("the answer", func() bool { return a.boxAnswered() && !a.sess.State.Live() })
	if got := lastUserOf(chat.requests()[0]); !strings.Contains(got, "the plan for spring") {
		t.Fatalf("the request lacks the quote: %q", got)
	}

	choose("the plan for autumn")
	a.postQueue(look)
	a.pump("the follow-up's quote", func() bool { return a.boxViewState().Selection == "the plan for autumn" })
	a.postQueue(func() { a.boxRemoveSelection(); a.boxQuote(notes, "the plan for autumn", "ax") })
	a.pump("the quote taken out", func() bool { return a.boxViewState().Selection == "" })
}

// TestClosedCardGivesTheFrontBack: closing a card leaves the main window
// where it was, behind the app the user was in last.
func TestClosedCardGivesTheFrontBack(t *testing.T) {
	front, activate := frontmostPID, activateTarget
	t.Cleanup(func() { frontmostPID, activateTarget = front, activate })
	frontmostPID = os.Getpid
	got := make(chan int, 1)
	activateTarget = func(pid int) (bool, time.Duration) { got <- pid; return true, 0 }
	a, _, _ := newTestApp(t)
	a.ov.native = true
	a.lastOther = proto.App{PID: 77}
	a.giveFrontBack(42)()
	if pid := <-got; pid != 77 {
		t.Errorf("activated %d, want the app the user was in last", pid)
	}
}
