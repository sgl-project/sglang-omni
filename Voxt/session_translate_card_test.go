package main

// VX-177: Translate beside a Rewrite card. With its card off, a Translate
// types into the app in front and leaves the card on screen, as a
// Transcribe does (wall 116); it used to hide the card while it ran. With
// its card on and sessions on, it is a new session, as a Rewrite press is
// (wall 144); it used to take the place of the Rewrite session's card and
// keep that session's title.

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestCardlessTranslateLeavesTheCard(t *testing.T) {
	chat := &fakeChat{texts: []string{"one", "Bonjour."}}
	a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
	selectNow(t, path, "")
	frame := a.ov.frame
	startSaying(a, tr, "translate/0", textEditApp, "hello")
	if !a.answer.open || a.under.open || a.ov.mode != ovAnswer || a.pill.mode != ovRecording || a.ov.frame != frame {
		t.Fatalf("recording: card open=%v under=%v mode=%s pill=%s frame=%v (was %v)",
			a.answer.open, a.under.open, a.ov.mode, a.pill.mode, a.ov.frame, frame)
	}
	tap(a, "translate/0", textEditApp)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	slackCardBack(t, a, "after the translation")
	if p := a.pasted(); len(p) != 1 || p[0].Text != "Bonjour." {
		t.Fatalf("pasted %+v", p)
	}
}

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
