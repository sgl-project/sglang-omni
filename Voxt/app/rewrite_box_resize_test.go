package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteBoxResizesFromItsEdges (wall 145): the Rewrite card resizes
// from its edges and corners like the answer card, the edges not held
// stay put, the size is Rewrite's when it lets go, and the size button
// gives the card size back.
func TestRewriteBoxResizesFromItsEdges(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
	w, h := a.boxFace()
	from := a.boxFrame()
	a.resizeBox(cardEdgeRight|cardEdgeBottom, 60, 30)
	a.resizeBox(cardEdgeRight|cardEdgeBottom, 20, 10)
	if got := a.boxFrame(); got.X != from.X || got.Y != from.Y || got.Width != from.Width+80 || got.Height != from.Height+40 {
		t.Fatalf("corner drag: %+v, from %+v", got, from)
	}
	a.endBoxResize()
	if got := a.prefs.Features.CardFrames[string(store.KindRewrite)]; got.W != w+80 || got.H != h+40 {
		t.Errorf("saved %+v, want %dx%d", got, w+80, h+40)
	}
	from = a.boxFrame()
	a.resizeBox(cardEdgeLeft, -50, 0)
	moved := a.boxFrame()
	if moved.X != from.X-50 || moved.X+moved.Width != from.X+from.Width || moved.Y != from.Y || moved.Height != from.Height {
		t.Fatalf("left edge: %+v, from %+v", moved, from)
	}
	a.endBoxResize()
	if got := a.boxFrame(); got != moved {
		t.Errorf("let go: %+v, dragged to %+v", got, moved)
	}
	a.setCardSize(string(store.KindRewrite), 1)
	if _, kept := a.prefs.Features.CardFrames[string(store.KindRewrite)]; kept {
		t.Error("a size picked on Rewrite's page kept the dragged size")
	}
}

// TestRewriteBoxSavedSizeKeepsItsBounds: the answer card shares Rewrite's
// saved size and may be lower than the Rewrite card's text box and
// buttons need, and a size saved on a larger display may not fit this one.
func TestRewriteBoxSavedSizeKeepsItsBounds(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
	a.setCardFrame(string(store.KindRewrite), settings.CardFrame{W: 400, H: 150})
	if w, h := a.boxFace(); w < layout.AnswerW || h < boxResizeMinH {
		t.Errorf("a saved 400x150: the Rewrite card %dx%d, want at least %dx%d", w, h, layout.AnswerW, boxResizeMinH)
	}
	a.setCardFrame(string(store.KindRewrite), settings.CardFrame{W: 5000, H: 5000})
	if w, h := a.boxFace(); w > layout.CardFillW(ovTestArea, a.prefs.Overlay.Margin) || h > ovTestArea.Height {
		t.Errorf("a saved 5000x5000: the Rewrite card %dx%d on a %dx%d work area", w, h, ovTestArea.Width, ovTestArea.Height)
	}
}
