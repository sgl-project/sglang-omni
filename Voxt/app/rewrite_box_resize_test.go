package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteBoxResizesFromItsEdges (wall 145): the Rewrite card resizes
// from its sides like the answer card, the edges not held
// stay put, the size is Rewrite's when it lets go, and the size button
// gives the card size back.
func TestRewriteBoxResizesFromItsEdges(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
	w, _ := a.boxFace()
	from := a.boxFrame()
	a.resizeBox(cardEdgeRight, 60, 0)
	a.resizeBox(cardEdgeRight, 20, 0)
	if got := a.boxFrame(); got.X != from.X || got.Y != from.Y || got.Width != from.Width+80 || got.Height != from.Height {
		t.Fatalf("right edge: %+v, from %+v", got, from)
	}
	a.endBoxResize()
	if got := a.prefs.Features.CardFrames[string(store.KindRewrite)]; got.W != w+80 || got.H != 0 {
		t.Errorf("saved %+v, want %d wide and the height left to the content", got, w+80)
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
	if w, h := a.boxFace(); w < layout.AnswerW || h < boxFaceMinH {
		t.Errorf("a saved 400x150: the Rewrite card %dx%d, want at least %dx%d", w, h, layout.AnswerW, boxFaceMinH)
	}
	a.setCardFrame(string(store.KindRewrite), settings.CardFrame{W: 5000, H: 5000})
	if w, h := a.boxFace(); w > layout.CardFillW(ovTestArea, a.prefs.Overlay.Margin) || h > ovTestArea.Height {
		t.Errorf("a saved 5000x5000: the Rewrite card %dx%d on a %dx%d work area", w, h, ovTestArea.Width, ovTestArea.Height)
	}
}

// TestRewriteBoxStaysWhereResized: near the screen's bottom the card opens
// up, its bottom edge in place. A drag of its side changes its width alone,
// and it opens there again; it was made 320 high meanwhile, and its place
// was saved lower by the difference.
func TestRewriteBoxStaysWhereResized(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea, fitH: 180}
	a.box.frame = a.boxFrame()
	low := a.box.frame
	low.Y = 640
	a.boxDraggedTo(low)
	a.releaseVoice()
	from := a.boxFrame()
	if a.voiceOpensDown(ovTestArea) || from.Y != low.Y {
		t.Fatalf("let go at %+v: it is at %+v, opens down %v", low, from, a.voiceOpensDown(ovTestArea))
	}
	a.resizeBox(cardEdgeRight, 80, 0)
	want := from
	want.Width += 80
	if got := a.boxFrame(); got != want {
		t.Errorf("dragging: %+v, want %+v", got, want)
	}
	a.endBoxResize()
	if got := a.boxFrame(); got != want {
		t.Errorf("let go: %+v, want %+v", got, want)
	}
}

// TestRewriteBoxOffersItsSides: only the edges that resize the card have a
// handle, its two sides.
func TestRewriteBoxOffersItsSides(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	handles := 0
	for _, label := range tt.AccessLabels() {
		if label == "Resize the card" {
			handles++
		}
	}
	if handles != 2 {
		t.Errorf("%d handles, want one at each side", handles)
	}
}
