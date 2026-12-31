package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// Chenyang 1798696633.378129 (the original thread is 1798480745.682049):
// Rewrite floats only while its own voice input/ASR is live. It can be
// covered while waiting to send, while the LLM writes, and after the answer.
// The old assertion was the Rewrite window's normal level during that voice
// work; the new assertion is its floating level, with no focus or window
// replacement. This replaces only the two general level expectations, not
// the cursor, session, draft, or streaming assertions.
func TestRewriteBoxFloatsOnlyDuringOwnASR(t *testing.T) {
	chat := &fakeChat{delay: 2 * time.Second, text: `{"title":"Rewrite","content":"Shorter answer."}`}
	a, _, timers := newBoxCoexistApp(t, "", chat, "make it shorter")
	newNativeBoxWindows(t, a)

	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "Rewrite voice is live", func() bool {
		return a.box.open && a.sess.Kind == "rewrite" && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
	})
	boxNativeSync(a)
	if a.box.win == nil {
		t.Fatal("Rewrite has no native window")
	}
	w := a.box.win.(*fakeBoxDropWindow)
	if !w.onTop {
		t.Fatalf("Rewrite voice/ASR is not floating: onTop=%v", w.onTop)
	}
	if w.focused != 1 {
		t.Fatalf("Rewrite opened by voice: focused %d times, want 1", w.focused)
	}
	boxWin := a.box.win
	focused, raised := w.focused, w.raised

	fireBoxHotkey(t, a, "rewrite/0", textEditApp) // stop: what was said waits
	pumpCoexist(t, a, timers, "what was said waits to be sent", func() bool { return a.box.held != "" && !a.sess.State.Live() })
	boxNativeSync(a)
	if w.onTop {
		t.Fatal("Rewrite waiting to send is still always-on-top")
	}
	a.boxSendNow()
	pumpCoexist(t, a, timers, "Rewrite LLM has started", func() bool {
		return a.sess.ID != "" && a.sess.State == session.Composing && a.sess.Card
	})
	boxNativeSync(a)
	if w.onTop {
		t.Fatal("Rewrite result/streaming card is still always-on-top")
	}
	if a.box.win != boxWin {
		t.Fatal("LLM level change replaced the Rewrite window")
	}
	// The stop is itself a click on the card and may take the front.
	// A later level-only sync must not add another focus or raise.
	focused, raised = w.focused, w.raised
	boxNativeSync(a)
	if w.focused != focused || w.raised != raised {
		t.Fatalf("LLM level sync focused or raised the box again: focused %d/%d raised %d/%d",
			w.focused, focused, w.raised, raised)
	}

	// A second press starts a follow-up while the first answer is streaming.
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "Rewrite follow-up voice is live", func() bool {
		return a.boxDictationAsk && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
	})
	boxNativeSync(a)
	if !w.onTop {
		t.Fatal("a fresh Rewrite voice/ASR did not restore floating level")
	}
	if a.box.win != boxWin {
		t.Fatal("fresh voice replaced the Rewrite window")
	}
}

// Taking the front while the selection is still being copied would send the
// ⌘C to VoxtNew instead of the user's app.
func TestRewriteBoxVoiceTakesFocusAfterSelectionCopy(t *testing.T) {
	a, _, _ := newBoxCoexistApp(t, "", &fakeChat{}, "make it shorter")
	newNativeBoxWindows(t, a)
	a.box = rewriteBox{open: true, shown: true}
	a.sess = session.Snapshot{ID: "r1", Kind: "rewrite", State: session.Recording, ReadingSelection: true}
	a.showBox(textEditApp, "r1")
	boxNativeSync(a)
	w := a.box.win.(*fakeBoxDropWindow)
	if !w.onTop || w.focused != 0 {
		t.Fatalf("while the selection is copied: onTop=%v, focused %d times, want floating and 0", w.onTop, w.focused)
	}
	a.sess.ReadingSelection = false
	boxNativeSync(a)
	if !w.onTop || w.focused != 1 {
		t.Fatalf("after the copy: onTop=%v, focused %d times, want floating and 1", w.onTop, w.focused)
	}
}

func TestRewriteBoxASRPredicateExcludesPolishing(t *testing.T) {
	a, _, _ := newBoxCoexistApp(t, "", &fakeChat{}, "make it shorter")
	a.box = rewriteBox{open: true, shown: true, session: "r1"}
	a.sess = session.Snapshot{ID: "r1", Kind: "rewrite", State: session.Recognizing, Polishing: true}
	if a.boxVoiceASR() {
		t.Fatal("LLM polishing is not ASR and must not keep the card floating")
	}
	a.sess.Polishing = false
	if !a.boxVoiceASR() {
		t.Fatal("recognition without polishing must keep the card floating")
	}
	a.sess.State = session.Composing
	if a.boxVoiceASR() {
		t.Fatal("LLM output must not keep the card floating")
	}
}
