package main

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A completed Rewrite answer and its draft stay restorable when the user
// clicks the translated result and leaves it with two Escapes: the first ends the editing, the second closes.
func TestTranslateCardFocusedEscapeRestoresRewrite(t *testing.T) {
	for _, tc := range []struct {
		name   string
		hotkey bool
	}{
		{name: "card-key"},
		{name: "cancel-hotkey", hotkey: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testTranslateCardFocusedEscapeRestoresRewrite(t, tc.hotkey)
		})
	}
}

func testTranslateCardFocusedEscapeRestoresRewrite(t *testing.T, viaHotkey bool) {
	const (
		firstAnswer = "First answer opening line.\nSecond answer line."
		translation = "M661_中文译文_聚焦后Esc"
		draft       = "before after"
	)
	selFile := filepath.Join(t.TempDir(), "selection")
	selectNow(t, selFile, "original selection")
	chat := &fakeChat{texts: []string{firstAnswer, translation}}
	a, tr, timers := newBoxCoexistApp(t, selFile, chat, "first instruction")
	newNativeBoxWindows(t, a)

	fireBoxHotkey(t, a, "rewrite/0", textEditApp)
	pumpCoexist(t, a, timers, "box recording", func() bool {
		return a.box.open && a.sess.Kind == store.KindRewrite && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
	})
	a.boxSendNow()
	pumpCoexist(t, a, timers, "first Rewrite answer", func() bool {
		return a.sess.State.Ended() && a.boxAnswered() && len(a.answer.turns) == 1 && a.answer.text == firstAnswer
	})
	a.boxActions().textChanged(draft)
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })

	slotBefore, slotsBefore := a.slot, len(a.slots)
	titlesBefore := make([]string, len(a.slots))
	for i, slot := range a.slots {
		titlesBefore[i] = slot.title
	}

	selectNow(t, selFile, "")
	tr.setText("source words to translate")
	fireBoxHotkey(t, a, "translate/0", textEditApp)
	pumpCoexist(t, a, timers, "translate recording beside box", func() bool {
		return a.sess.Kind == store.KindTranslate && a.sess.State == session.Recording && !a.sess.ReadingSelection && len(a.sess.Levels) >= 5
	})
	fireBoxHotkey(t, a, "translate/0", textEditApp)
	pumpCoexist(t, a, timers, "translation guest card", func() bool {
		return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate && a.answer.temporary
	})

	tt := cardTester(t, a.app)
	frames(tt)
	if err := tt.Click(translation); err != nil {
		t.Fatalf("%v; visible text: %q", err, firstTexts(tt))
	}
	frames(tt)
	tt.Advance(pressSettles + 20*time.Millisecond)
	frames(tt)
	if !a.answer.ui.editing {
		t.Fatalf("a click opened no field: %q", firstTexts(tt))
	}
	cancel := func() {
		fireBoxHotkey(t, a, proto.HotkeyCancel, textEditApp)
		frames(tt)
	}
	if viaHotkey {
		cancel()
	} else {
		tt.Key(0, ui.KeyEscape)
		frames(tt)
	}
	if a.answer.ui.editing || !a.answer.open || a.answer.kind != store.KindTranslate {
		t.Fatalf("first Escape: editing %v, open %v, kind %s", a.answer.ui.editing, a.answer.open, a.answer.kind)
	}
	sent := len(chat.requests())
	cancel() // the card view has no Escape of its own: this is the global shortcut

	if !a.box.open || a.slot != slotBefore || len(a.slots) != slotsBefore {
		t.Fatalf("Escape changed the Rewrite box or tabs: box %v slot %d/%d slots %d/%d", a.box.open, a.slot, slotBefore, len(a.slots), slotsBefore)
	}
	if !a.answer.open || a.answer.kind != store.KindRewrite || a.answer.temporary || a.answer.text != firstAnswer || len(a.answer.turns) != 1 {
		t.Fatalf("Escape did not restore the original Rewrite answer: %+v", a.answer)
	}
	if len(chat.requests()) != sent {
		t.Fatal("Escape sent something")
	}
	if a.boxTextContent() != draft {
		t.Fatalf("Escape did not restore the draft: %q, want %q", a.boxTextContent(), draft)
	}
	for i, slot := range a.slots {
		if slot.title != titlesBefore[i] {
			t.Fatalf("Escape changed tab %d title: %q, want %q", i, slot.title, titlesBefore[i])
		}
	}
}
