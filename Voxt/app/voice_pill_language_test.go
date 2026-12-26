package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestBarLanguageOpensTheMenu: a click on the bar's language opens the
// languages above it, as the bar is near the bottom of the screen, the
// current one checked; the end of the recording takes the menu away.
func TestBarLanguageOpensTheMenu(t *testing.T) {
	a, _, _ := newTestApp(t)
	recording := session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Recording, Switchable: true, TargetLanguage: "ja"}
	snap(a, recording)
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	click(t, tt, "→ Japanese")
	menu := a.ov.projection.view.Menu
	if !a.ov.lang.shown || menu == nil || menu.Kind != sessionMenuLanguage || menu.SelectedIndex < 0 || menu.Options[menu.SelectedIndex].Language != "ja" {
		t.Fatalf("menu shown=%v %+v", a.ov.lang.shown, menu)
	}
	if m, pill := a.ov.lang.frame, a.ov.frame; m.Y+m.Height-layout.Pad > pill.Y+layout.Pad {
		t.Errorf("menu %+v covers the bar %+v", m, pill)
	}
	recording.State = session.Recognizing
	snap(a, recording)
	if a.ov.lang.shown || a.answer.ui.langOpen {
		t.Error("the menu stayed after the recording")
	}
	// No choice while it cannot change: a plain label.
	snap(a, session.Snapshot{ID: "t2", Kind: store.KindTranslate, State: session.Recording, TargetLanguage: "ja"})
	if a.togglePillLangMenu(); a.ov.lang.shown {
		t.Error("the menu opened for a recording that cannot change")
	}
}
