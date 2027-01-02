package main

import (
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Translate's shortcut during a Rewrite recording takes the words and
// leaves the card, what was typed in it and what was already said there,
// and its bar does not cover the card.
func TestSwitchByShortcutKeepsRewriteCard(t *testing.T) {
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "")
	a, tr, timers := newBoxCoexistApp(t, selFile, &fakeChat{text: "翻译结果，内容完整。"}, "spoken words")
	newNativeBoxWindows(t, a)
	tr.setText("spoken words")
	recording := func() {
		pumpCoexist(t, a, timers, "the recording", func() bool {
			return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
		})
	}
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	recording()
	fireBoxHotkey(t, a, "transcribe/0", textEditApp) // ends it: the words wait in the card
	pumpCoexist(t, a, timers, "the words in the card", func() bool { return a.box.held != "" && !a.sess.State.Live() })
	said := a.box.held
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	recording()
	a.boxActions().textChanged("typed in the card")
	kept := func() bool { return a.box.open && a.box.text == "typed in the card" && a.box.held == said }
	id := a.sess.ID
	fireBoxHotkey(t, a, "translate/0", textEditApp)
	pumpCoexist(t, a, timers, "the switch", func() bool { return a.sess.Kind == store.KindTranslate })
	if !kept() || !a.box.shown || !a.guestBesideBox() {
		t.Fatalf("card open %v shown %v text %q said %q beside %v", a.box.open, a.box.shown, a.box.text, a.box.held, a.guestBesideBox())
	}
	assertPillClearOfCard(t, a, "the switch")
	// The key that began the recording still ends it.
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "the end", func() bool { return a.sess.ID == id && a.sess.State.Ended() })
	if p := a.pasted(); !kept() || a.answer.open || len(p) != 1 {
		t.Fatalf("after the words: card open %v text %q answer %v pasted %+v", a.box.open, a.box.text, a.answer.open, p)
	}
}
