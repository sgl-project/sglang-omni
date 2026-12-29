package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestScaledCardViewScalesTextAndHitTesting(t *testing.T) {
	measure := func(scale float64) (ui.Rect, ui.Rect, bool) {
		t.Helper()
		clicked := false
		tt := ui.NewTester(func(c *ui.Context) {
			scaledCardView(scale, func(c *ui.Context) {
				if ui.Button(c.Key("open"), "Open").Clicked() {
					clicked = true
				}
				ui.Text(c, "A transcript line").FixedLineHeight(20)
			})(c)
		}, 400, 300)
		frames(tt)
		button, ok := tt.Find("Open")
		if !ok {
			t.Fatal("Open is not drawn")
		}
		text, ok := tt.Find("A transcript line")
		if !ok {
			t.Fatal("the transcript is not drawn")
		}
		if err := tt.ClickControl("Open"); err != nil {
			t.Fatalf("Open does not take a click at scale %.2f: %v", scale, err)
		}
		return button, text, clicked
	}
	_, baseText, baseClicked := measure(1)
	if !baseClicked {
		t.Fatal("the unscaled control was not clicked")
	}
	for _, scale := range []float64{0.9, 1.25} {
		button, text, clicked := measure(scale)
		if !clicked {
			t.Errorf("the control at scale %.2f was not clicked", scale)
		}
		if want := baseText.H * float32(scale); text.H < want-0.05 || text.H > want+0.05 {
			t.Errorf("text height at scale %.2f = %.2f, want %.2f", scale, text.H, want)
		}
		if button.X < 0 || button.Y < 0 || button.X+button.W > 400 || button.Y+button.H > 300 {
			t.Errorf("the control at scale %.2f is outside its window: %+v", scale, button)
		}
	}
}

// TestSessionCardsFollowAppearanceScale exercises the production card content
// path, including its native window size. It intentionally uses only the app
// entry point so it fails on a tree where Appearance scale does not reach cards.
func TestSessionCardsFollowAppearanceScale(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.measureHook = nil
	now := time.Now()
	snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: now})
	snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Done, Result: "Card text", Card: true, Delivery: deliver.ReasonNotEditable})
	textAt := func(scale float64) ui.Rect {
		t.Helper()
		a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = scale })
		w, h := a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad
		nativeW, nativeH := int(float64(w)*scale), int(float64(h)*scale)
		tt := hudTester(a.overlayView, nativeW, nativeH)
		frames(tt)
		text, ok := tt.Find("Card text")
		if !ok {
			t.Fatalf("the answer card is not drawn at scale %.2f: %q", scale, tt.Texts())
		}
		return text
	}
	base := textAt(1)
	large := textAt(1.25)
	if large.H < base.H*1.2 {
		t.Fatalf("the card text did not follow Appearance scale: base %.2f, 125%% %.2f", base.H, large.H)
	}
}
