package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// stubNativeOverlay lets the native card paths run without a display
// server: the headless tester has no mygo main loop to ask for one.
func stubNativeOverlay(t *testing.T, a *app) {
	t.Helper()
	savedFrame, savedPointer := overlayFocusedWindowFrame, overlayPointerDisplay
	overlayFocusedWindowFrame = func() (macx.WindowFrame, bool) { return macx.WindowFrame{}, false }
	overlayPointerDisplay = func() mygo.Display { return mygo.Display{ID: 1, Label: "test", WorkArea: ovTestArea} }
	t.Cleanup(func() { overlayFocusedWindowFrame, overlayPointerDisplay = savedFrame, savedPointer })
	a.ov.native = true
}

// answeredRewriteWindow puts an answered Rewrite card's panel on screen
// and returns its window and the shortcut the card shows.
func answeredRewriteWindow(t *testing.T) (*app, *fakeBoxWindow, string) {
	t.Helper()
	a, _, _ := newTestApp(t)
	stubNativeOverlay(t, a)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "Control+RightOption", Trigger: settings.TriggerTap}}
		s.Appearance.ReduceMotion = true // fade at once: no timer after the test
	})
	a.answer = answerCard{open: true, id: "v1", conv: "v1", kind: store.KindRewrite, text: "Shorter.", conversation: true,
		turns: []compose.Turn{{Instruction: "make it shorter", Answer: compose.Answer{Content: "Shorter."}}}}
	w := &fakeBoxWindow{}
	a.box = rewriteBox{open: true, shown: true, win: w, winShown: true}
	a.boxSync() // the card is on screen with its hint
	view := a.boxViewState()
	if view.Card == nil || !view.Card.CanFollowUp {
		t.Fatalf("the answered card takes no follow-up to begin with: %+v", view)
	}
	key := a.sessionCardProjectionInput().FollowKeys
	if key == "" || !strings.Contains(view.Card.FollowTooltip, key) || view.SpeakKeys == "" {
		t.Fatalf("the open card shows no Rewrite shortcut to begin with: %q, %q", view.Card.FollowTooltip, view.SpeakKeys)
	}
	return a, w, key
}

// visibleCard is the card the on-screen window draws: the cached
// projection, read without refreshing it.
func visibleCard(a *app) *sessionCardViewState {
	return a.ov.projection.view.Card
}

func visibleCardTooltip(a *app) string {
	card := visibleCard(a)
	if card == nil {
		return ""
	}
	return card.FollowTooltip
}

// TestEditedRewriteHotkeyLeavesVoiceHints: removing or changing the Rewrite
// shortcut refreshes the same open card instead of leaving its old chord up.
func TestEditedRewriteHotkeyLeavesVoiceHints(t *testing.T) {
	for _, test := range []struct {
		name    string
		hotkeys []settings.Hotkey
		want    string
	}{
		{name: "removed", want: ""},
		{name: "changed", hotkeys: []settings.Hotkey{{Keys: "RightCommand", Trigger: settings.TriggerTap}}, want: "Right ⌘"},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, w, oldKey := answeredRewriteWindow(t)
			before := w.invalidations

			a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Hotkeys = test.hotkeys })

			card := visibleCard(a)
			if card == nil || strings.Contains(card.FollowTooltip, oldKey) {
				t.Errorf("the visible card still draws the old shortcut: %q", visibleCardTooltip(a))
			}
			if test.want != "" && (card == nil || !strings.Contains(card.FollowTooltip, test.want)) {
				t.Errorf("the visible card does not draw the new shortcut %q: %q", test.want, visibleCardTooltip(a))
			}
			if w.invalidations <= before {
				t.Errorf("the visible card was not redrawn after the shortcut edit (%d invalidations, was %d)", w.invalidations, before)
			}
			if got := a.boxViewState().SpeakKeys; got != test.want {
				t.Errorf("the microphone shows %q, want %q", got, test.want)
			}
		})
	}
}
