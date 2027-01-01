package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestAnswerWidthAfterThePreview: the answer keeps the preview's width, but
// never under a card's, and never over the size the user picked or dragged.
func TestAnswerWidthAfterThePreview(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranslate, store.KindRewrite} {
		for _, live := range []bool{false, true} {
			for step := range 3 {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) {
					s.Overlay.LiveLines = live
					s.Features.CardSizes = map[string]int{string(kind): step}
				})
				shot := session.Snapshot{ID: "p", Kind: kind, State: session.Reading, Selection: "A goroutine is a lightweight thread.", Raw: "shorter"}
				snap(a, shot)
				want := max(a.ov.w, layout.AnswerW)
				if step > 0 {
					want = layout.CardSizes[step].W
				}
				shot.State, shot.Card, shot.Result, shot.Delivery = session.Done, true, "Translated text.", deliver.ReasonCard
				snap(a, shot)
				if a.ov.w != want {
					t.Errorf("%s, live lines %t, size %d: %d wide, want %d", kind, live, step, a.ov.w, want)
				}
				a.resizeCard(cardEdgeRight, 80, 0)
				a.endCardResize()
				a.overlaySync()
				if a.ov.w != want+80 {
					t.Errorf("%s, live lines %t, size %d: %d wide after a drag, want %d", kind, live, step, a.ov.w, want+80)
				}
			}
		}
	}
}
