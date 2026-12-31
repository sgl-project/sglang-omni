package main

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/egoist/mygo"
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

// TestRewriteBoxOffersEveryEdge: each side and corner has a handle.
func TestRewriteBoxOffersEveryEdge(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	handles := 0
	for _, label := range tt.AccessLabels() {
		if label == "Resize the card" {
			handles++
		}
	}
	if handles != len(cardResizeHandles) {
		t.Errorf("%d handles, want %d", handles, len(cardResizeHandles))
	}
}

// TestRewriteBoxKeepsADraggedHeight: the card opens as high as its content.
// Dragged higher, past the most it grows to by itself, or lower, it keeps
// that height whatever it holds, and the edge not held stays put.
func TestRewriteBoxKeepsADraggedHeight(t *testing.T) {
	for _, sessions := range []bool{false, true} {
		for _, dy := range []float32{420, -150} {
			t.Run(fmt.Sprintf("sessions-%t/%v", sessions, dy), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.setSessionsOn(sessions)
				area := mygo.Rectangle{Width: 1440, Height: 1200}
				a.box = rewriteBox{open: true, shown: true, area: area, fitH: 600}
				a.box.frame = a.boxFrame()
				from := a.boxFrame()
				edge := cardEdgeBottom
				if !a.voiceOpensDown(area) {
					edge, dy = cardEdgeTop, -dy
				}
				a.resizeBox(edge, 0, dy)
				held := a.boxFrame()
				a.endBoxResize()
				want := from.Height + int(max(dy, -dy))
				if (edge == cardEdgeBottom) != (dy > 0) {
					want = from.Height - int(max(dy, -dy))
				}
				if sessions {
					want = max(want, a.sessionLeastHeight()+2*layout.Pad)
				}
				if held.Height != want || held.Width != from.Width {
					t.Fatalf("dragged to %+v from %+v, want %d high", held, from, want)
				}
				if edge == cardEdgeTop && held.Y+held.Height != from.Y+from.Height || edge == cardEdgeBottom && held.Y != from.Y {
					t.Errorf("the edge not held moved: %+v, from %+v", held, from)
				}
				for _, fit := range []int{130, 600, 2000} {
					a.box.fitH = fit
					if got := a.boxFrame(); got != held {
						t.Errorf("content of %d: %+v, dragged to %+v", fit, got, held)
					}
				}
			})
		}
	}
}

// TestRewriteBoxLetGoStaysAsHeld: with the pointer on the card's own handles,
// however far it goes, letting go moves nothing, and the card opens at that
// size again, also after a restart.
func TestRewriteBoxLetGoStaysAsHeld(t *testing.T) {
	area := mygo.Rectangle{Width: 1440, Height: 900}
	for _, sessions := range []bool{false, true} {
		for _, place := range []float64{0.1, 0.5, 0.95} {
			for _, edges := range []uint8{cardEdgeTop, cardEdgeBottom, cardEdgeTop | cardEdgeLeft, cardEdgeBottom | cardEdgeRight} {
				for _, dy := range []float32{-2000, -300, -40, 40, 300, 2000} {
					t.Run(fmt.Sprintf("sessions-%t/at-%v/edges-%d/%v", sessions, place, edges, dy), func(t *testing.T) {
						a, _, _ := newTestApp(t)
						a.setSessionsOn(sessions)
						a.updateSettings(func(s *settings.Settings) {
							s.Panel = s.Panel.Moved(a.screens[area], settings.PanelPlace{X: .5, Y: place})
						})
						open := func(a *app) {
							a.box = rewriteBox{open: true, shown: true, area: area, fitH: 300}
							a.box.frame = a.boxFrame()
						}
						open(a)
						w, h := a.boxFace()
						w, h = w+2*layout.Pad, h+2*layout.Pad
						tt := hudTester(a.boxView, w, h)
						frames(tt)
						x, y := float32(w/2), float32(layout.Pad+2)
						if edges&cardEdgeLeft != 0 {
							x = layout.Pad + 2
						} else if edges&cardEdgeRight != 0 {
							x = float32(w - layout.Pad - 2)
						}
						if edges&cardEdgeBottom != 0 {
							y = float32(h - layout.Pad - 2)
						}
						tt.Press(x, y)
						tt.Move(x, y+dy/2)
						frames(tt)
						tt.Move(x, y+dy)
						frames(tt)
						if a.box.resize.edges != edges {
							t.Fatalf("the pointer holds %d, want %d", a.box.resize.edges, edges)
						}
						held := a.boxFrame()
						tt.Release(x, y+dy)
						frames(tt)
						if got := a.boxFrame(); a.box.resize.edges != 0 || got != held {
							t.Fatalf("let go: %+v, held at %+v", got, held)
						}
						a.closeBox()
						open(a)
						if got := a.boxFrame(); got != held {
							t.Errorf("opened again: %+v, left at %+v", got, held)
						}
						saved, err := json.Marshal(a.prefs)
						if err != nil {
							t.Fatal(err)
						}
						b, _, _ := newTestApp(t)
						b.updateSettings(func(s *settings.Settings) { err = json.Unmarshal(saved, s) })
						open(b)
						if got := b.boxFrame(); err != nil || got != held {
							t.Errorf("after a restart: %+v, left at %+v, error %v", got, held, err)
						}
					})
				}
			}
		}
	}
}
