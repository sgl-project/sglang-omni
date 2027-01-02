package main

import (
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Translate's shortcut during a Rewrite recording takes the words and
// leaves the card and what was typed in it.
func TestSwitchByShortcutKeepsRewriteCard(t *testing.T) {
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "")
	a, tr, timers := newBoxCoexistApp(t, selFile, &fakeChat{text: "翻译结果，内容完整。"}, "spoken words")
	newNativeBoxWindows(t, a)
	tr.setText("spoken words")
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "the recording", func() bool {
		return a.box.open && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
	})
	a.boxActions().textChanged("typed in the card")
	id := a.sess.ID
	fireBoxHotkey(t, a, "translate/0", textEditApp)
	pumpCoexist(t, a, timers, "the switch", func() bool { return a.sess.Kind == store.KindTranslate })
	if !a.box.open || !a.box.shown || a.box.text != "typed in the card" || !a.guestBesideBox() {
		t.Fatalf("card open %v shown %v text %q beside %v", a.box.open, a.box.shown, a.box.text, a.guestBesideBox())
	}
	// The key that began the recording still ends it.
	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "the end", func() bool { return a.sess.ID == id && a.sess.State.Ended() })
	if p := a.pasted(); !a.box.open || a.box.text != "typed in the card" || a.answer.open || len(p) != 1 {
		t.Fatalf("after the words: card open %v text %q answer %v pasted %+v", a.box.open, a.box.text, a.answer.open, p)
	}
}
