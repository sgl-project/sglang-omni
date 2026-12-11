package main

// VX-177: with sessions on and Translate's card on, a Translate beside a
// Rewrite card is a new session, as a Rewrite press is (wall 144); it used
// to take the place of the Rewrite session's card and keep that session's
// title.

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestTranslateCardOpensItsOwnSession(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "Bonjour.", "Greeting", "Greeting"}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	sessionsOn(a)
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })
	first, conv := a.slot, a.answer.conv
	selectNow(t, path, "")
	startSaying(a, tr, "translate/0", textEditApp, "hello")
	tap(a, "translate/0", textEditApp)
	a.pump("the translation's card", func() bool {
		return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate
	})
	if len(a.slots) != 2 || a.slot == first || a.slots[0].id != first {
		t.Fatalf("sessions %d, current %d (Rewrite's was %d)", len(a.slots), a.slot, first)
	}
	if p := a.slots[0]; conv == "" || p.conv != conv && p.answer.conv != conv {
		t.Fatalf("the Rewrite session lost its conversation: conv %q, card %q, want %q", p.conv, p.answer.conv, conv)
	}
	a.switchSession(first)
	a.pump("the Rewrite card back", func() bool { return a.answer.open && a.answer.text == "one" })
	if a.answer.kind != store.KindRewrite {
		t.Fatalf("session 1's card is a %s card", a.answer.kind)
	}
}

// A refused Translate shows its notice, though the new session it
// opened gives way to the Rewrite session again.
func TestRefusedTranslateCardKeepsItsNotice(t *testing.T) {
	chat := &fakeChat{texts: []string{"one"}}
	a, _, _ := rewriteSelecting(t, chat, chatA, "summarize")
	sessionsOn(a)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.ShowCard, s.Features.Translate.LLM, s.Features.Translate.Fallback = true, "gone", ""
	})
	first := a.slot
	tap(a, "translate/0", textEditApp)
	if len(a.slots) != 1 || a.slot != first {
		t.Fatalf("sessions %d, current %d, want only %d", len(a.slots), a.slot, first)
	}
	if a.notice == nil || a.notice.text != "No language model is set up." {
		t.Fatalf("notice = %+v", a.notice)
	}
}
