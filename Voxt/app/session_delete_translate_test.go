package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Returning to an existing Translate session must leave the session controls
// accessible even if the preference for future translations has changed.
func TestDeleteSessionReturnsToSavedTranslation(t *testing.T) {
	for _, name := range []string{"unchanged", "disabled_after_creation"} {
		t.Run(name, func(t *testing.T) {
			chat := &fakeChat{texts: []string{"one", "Good morning.", "Greeting", "Greeting", "Greeting"}}
			a, tr, path := rewriteSelecting(t, chat, chatA, "summarize")
			sessionsOn(a)
			a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })
			// Beside an open box a Translate card is a temporary guest in the
			// box's slot; this test needs a translation's own saved session.
			a.dropBox()
			a.boxSync()
			selectNow(t, path, "")
			startSaying(a, tr, "translate/0", textEditApp, "早上好")
			tap(a, "translate/0", textEditApp)
			a.pump("the translation's card", func() bool {
				return a.sess.State.Ended() && a.answer.open && a.answer.kind == store.KindTranslate
			})
			if a.answer.text != "Good morning." || a.answer.problem != nil {
				t.Fatalf("expected a translated result, got %q (%v)", a.answer.text, a.answer.problem)
			}
			translated := a.slot
			rewriteSaid(t, a, tr, slackApp, "draft", "Greeting")
			if name == "disabled_after_creation" {
				a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = false })
			}
			if a.slot == translated || len(a.slots) != 3 || chipLine(a) == "" {
				t.Fatalf("expected a third session with controls, got %q", chipLine(a))
			}
			a.deleteSession(a.slot)
			if len(a.slots) != 2 || a.slot != translated || !a.answer.open || a.answer.kind != store.KindTranslate {
				t.Fatal("deleting the last session did not return to the translation")
			}
			if chips := a.cachedCard().Sessions; len(chips) != 2 || !chips[1].Current || chips[1].ID != translated {
				t.Errorf("expected both sessions with the translation selected, got %+v", chips)
			}
			a.switchSession(0)
			a.switchSession(translated)
			if !a.answer.open || a.answer.kind != store.KindTranslate || len(a.cachedCard().Sessions) != 2 {
				t.Fatal("switching away discarded the translation or its controls")
			}
			// Closing the card leaves the conversation on disk. Returning to
			// its slot must restore the controls with the translation.
			conv := a.answer.conv
			a.closeAnswer()
			a.switchSession(0)
			a.switchSession(translated)
			a.pump("the translation restored from history", func() bool { return a.answer.open && a.answer.conv == conv })
			if len(a.cachedCard().Sessions) != 2 {
				t.Fatal("restored translation lost its session row")
			}
			a.deleteSession(translated)
			if len(a.slots) != 1 || a.slot == translated || !a.answer.open || a.answer.kind != store.KindRewrite {
				t.Fatal("could not continue deleting from the translation")
			}
		})
	}
}
