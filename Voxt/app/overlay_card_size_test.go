package main

// The answer card’s sizes: the feature page’s setting, the size its
// edges are dragged to, and the fill size’s work-area clamp.

import (
	"bytes"
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/ink"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestCardSizes: a feature's page sets its own answer card size; a larger
// card is wider, and any card grows with a long answer to the work
// area's height, its ink still from padding to padding. The other features keep theirs
// (#3644 FB41: a long explanation read badly in the small card).
func TestCardSizes(t *testing.T) {
	if hotkey.Transcribe != string(store.KindTranscribe) || hotkey.Translate != string(store.KindTranslate) || hotkey.Rewrite != string(store.KindRewrite) {
		t.Fatal("Features.CardSizes's keys: the pages' feature ids are not store.Kind's")
	}
	a, _ := pageTester(t, "/rewrite")
	a.setCardSize(hotkey.Rewrite, 2)
	if got := a.settings.Get().Features.CardSizes; got[hotkey.Rewrite] != 2 || len(got) != 1 {
		t.Fatalf("card sizes %v", got)
	}
	long := strings.Repeat("A goroutine is a lightweight thread managed by the Go runtime. ", 90)
	a.ov.area = a.overlayArea() // as when the card shows: its size depends on the screen's room
	for _, c := range []struct {
		kind store.Kind
		size layout.CardSize
	}{{store.KindRewrite, layout.CardSizes[2]}, {store.KindTranslate, layout.CardSize{W: layout.CardLongW}}} {
		a.answer = answerCard{open: true, kind: c.kind, text: long}
		want := layout.CardChrome + a.cardBodyMax(a.cachedCardRef())
		if w, h, _ := a.cardSize(); w != c.size.W || h != want {
			t.Errorf("%s: %d×%d, want %d×%d", c.kind, w, h, c.size.W, want)
		}
	}
	defer func() { a.measureHook = guessText }()
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: long}
	a.overlaySync()
	img := renderOverlay(t, a)
	if _, bad := ink.Check(img, 2, cardInkWant(ink.Want{W: a.ov.w, H: a.ov.h}, a.cachedCardRef())); len(bad) > 0 || a.ov.w != layout.CardSizes[2].W {
		t.Errorf("the large card, %d wide: %v", a.ov.w, bad)
	}
	if dir := os.Getenv("VOXTNEW_INK"); dir != "" {
		var b bytes.Buffer
		png.Encode(&b, img)
		os.WriteFile(filepath.Join(dir, "card-large.png"), b.Bytes(), 0o644)
	}
}

// TestCardResizesFromItsEdges (wall 145): a drag on the card's corner
// resizes it in both axes at once, a drag on its left edge widens it
// leftward while its right edge stays, and the size is saved for the
// feature: the next card has it, until the feature's page picks a size.
func TestCardResizesFromItsEdges(t *testing.T) {
	a, _, _ := newTestApp(t)
	open := func() {
		a.answer = answerCard{open: true, kind: store.KindRewrite, text: strings.Repeat("A goroutine is a lightweight thread. ", 6)}
		a.overlaySync()
	}
	open()
	tt := hudTester(a.overlayView, layout.CardFillW(ovTestArea, a.prefs.Overlay.Margin)+2*layout.Pad, 900)
	frames(tt)
	// The card grows to its text as drawn at its own width (wall 176):
	// let it settle in a window of its size before measuring the drag.
	for range 2 {
		tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		frames(tt)
	}
	drag := func(x, y, dx, dy float32) {
		t.Helper()
		// The window is the card's face and its margin, as on screen: the
		// face fills the window, so a larger one puts its corner elsewhere.
		tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		tt.Advance(time.Second)
		tt.Press(x, y)
		tt.Move(x+dx/2, y+dy/2)
		frames(tt)
		tt.Move(x+dx, y+dy)
		frames(tt)
		tt.Release(x+dx, y+dy)
		frames(tt)
	}
	w, h, from := a.ov.w, a.ov.h, a.ov.frame
	drag(float32(layout.Pad+w-4), float32(layout.Pad+h-4), 120, 60)
	if a.ov.w != w+120 || a.ov.h != h+60 {
		t.Fatalf("the corner dragged 120×60: the card %d×%d, want %d×%d", a.ov.w, a.ov.h, w+120, h+60)
	}
	if a.ov.frame.X != from.X || a.ov.frame.Y != from.Y {
		t.Errorf("the corner drag moved the card's top-left to %+v from %+v", a.ov.frame, from)
	}
	w, h, from = a.ov.w, a.ov.h, a.ov.frame
	drag(float32(layout.Pad+2), float32(layout.Pad+h/2), -80, 0)
	if a.ov.w != w+80 || a.ov.h != h {
		t.Fatalf("the left edge dragged 80: the card %d×%d, want %d×%d", a.ov.w, a.ov.h, w+80, h)
	}
	if right := a.ov.frame.X + a.ov.frame.Width; right != from.X+from.Width {
		t.Errorf("the left edge drag moved the right edge to %d from %d", right, from.X+from.Width)
	}
	want := settings.CardFrame{W: w + 80, H: h}
	if got := a.settings.Get().Features.CardFrames; got[hotkey.Rewrite] != want || len(got) != 1 {
		t.Fatalf("saved frames %v, want rewrite %v", got, want)
	}
	a.closeAnswer()
	open()
	if a.ov.w != want.W || a.ov.h != want.H {
		t.Errorf("the next card %d×%d, want the saved %v", a.ov.w, a.ov.h, want)
	}
	a.setCardSize(hotkey.Rewrite, 1)
	open()
	if got := a.settings.Get().Features.CardFrames; len(got) != 0 || a.ov.w != layout.CardSizes[1].W {
		t.Errorf("after the page picked Medium: frames %v, the card %d wide", got, a.ov.w)
	}
}

// TestCardLeftEdgeResizeIsNoWindowDrag: a left edge dragged fast moves the
// window before the window server reports it there, with the button down.
// That move is the resize's own, not the user dragging the card: the right
// edge stays and the drag goes on.
func TestCardLeftEdgeResizeIsNoWindowDrag(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: strings.Repeat("A goroutine is a lightweight thread. ", 6)}
	a.overlaySync()
	start, w := a.ov.frame, a.ov.w
	previousBounds, previousDown := overlayWindowBounds, overlayPointerDown
	overlayWindowBounds = func(draggedWindow, bool) mygo.Rectangle { return start } // trails the resize
	overlayPointerDown = func() bool { return true }
	t.Cleanup(func() { overlayWindowBounds, overlayPointerDown = previousBounds, previousDown })
	a.ov.win = new(mygo.Window) // stands in for the window, which a test does not draw
	t.Cleanup(func() { a.ov.win = nil })

	a.resizeCard(cardEdgeLeft, -40, 0)
	a.resizeCard(cardEdgeLeft, -40, 0)
	if a.hold.on || a.ov.w != w+80 {
		t.Fatalf("dragging %v, the card %d wide, want a resize to %d", a.hold.on, a.ov.w, w+80)
	}
	if right := a.ov.frame.X + a.ov.frame.Width; right != start.X+start.Width {
		t.Errorf("the right edge went to %d from %d", right, start.X+start.Width)
	}
}

// TestCardFillSize: the fill size takes the width the work area leaves
// for the card, never less than the large card, the card's window
// stays inside the work area, and a rendered fill card passes the ink
// check (its width is no CardSizes literal).
func TestCardFillSize(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	for _, area := range []mygo.Rectangle{
		{X: 0, Y: 25, Width: 2560, Height: 1415},
		{X: 0, Y: 25, Width: 1280, Height: 600},
		{X: 0, Y: 25, Width: 900, Height: 600},
		{X: 0, Y: 25, Width: 520, Height: 600},
	} {
		ovTestArea = area
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Features.CardSizes = map[string]int{hotkey.Rewrite: 3} })
		a.answer = answerCard{open: true, kind: store.KindRewrite, text: "Short."}
		a.overlaySync()
		if want := layout.CardFillW(area, a.prefs.Overlay.Margin); a.ov.w != want {
			t.Errorf("area %+v: the card %d wide, want the fill width %d", area, a.ov.w, want)
		}
		if f := a.ov.frame; f.X < area.X || f.X+f.Width > area.X+area.Width {
			t.Errorf("area %+v: the card's window %+v reaches past it", area, f)
		}
		img := renderOverlay(t, a)
		if _, bad := ink.Check(img, 2, cardInkWant(ink.Want{W: a.ov.w, H: a.ov.h}, a.cachedCardRef())); len(bad) > 0 {
			t.Errorf("area %+v: the fill card's ink: %v", area, bad)
		}
		if dir := os.Getenv("VOXTNEW_INK"); dir != "" {
			var b bytes.Buffer
			png.Encode(&b, img)
			os.WriteFile(filepath.Join(dir, fmt.Sprintf("card-fill-%d.png", area.Width)), b.Bytes(), 0o644)
		}
	}
}

// TestCardFillInk: the fill card passes the same pixel geometry checks as
// the fixed widths, including its text and the resized corner control.
func TestCardFillInk(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.CardSizes = map[string]int{hotkey.Rewrite: 3} })
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: strings.Repeat("A goroutine is a lightweight thread. ", 30)}
	a.overlaySync()
	img := renderOverlay(t, a)
	if _, bad := ink.Check(img, 2, cardInkWant(ink.Want{W: a.ov.w, H: a.ov.h}, a.cachedCardRef())); len(bad) > 0 {
		t.Errorf("fill card ink: %v", bad)
	}
}

// TestCardFillFollowsDraggedDisplay: dragging Fill to another display
// recomputes its width from that display's work area.
func TestCardFillFollowsDraggedDisplay(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	ovTestArea = mygo.Rectangle{X: 0, Y: 25, Width: 2560, Height: 1415}
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.CardSizes, s.Overlay.Margin = map[string]int{hotkey.Rewrite: 3}, 96
	})
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: "Short."}
	a.overlaySync()
	if a.ov.w != 2332 {
		t.Fatalf("initial fill width %d, want 2332", a.ov.w)
	}
	ovTestArea = mygo.Rectangle{X: 2560, Y: 25, Width: 1440, Height: 875}
	bounds := mygo.Rectangle{X: 2700, Y: 100, Width: a.ov.w + 2*layout.Pad, Height: a.ov.h + 2*layout.Pad}
	a.overlayDraggedTo(bounds)
	a.releaseVoice()
	a.overlayRestyle()
	if want := layout.CardFillW(ovTestArea, a.prefs.Overlay.Margin); a.ov.w != want {
		t.Errorf("after dragging to the narrower display: width %d, want %d", a.ov.w, want)
	}
	if frame := a.ov.frame; frame.X < ovTestArea.X-layout.Pad || frame.X+frame.Width > ovTestArea.X+ovTestArea.Width+layout.Pad {
		t.Errorf("after dragging: window %+v leaves work area %+v", frame, ovTestArea)
	}
}

// TestCardFitsTheScreen: a large card with a long answer on a short
// screen keeps its text to the room the work area leaves, instead of
// reaching past the screen's other edge.
func TestCardFitsTheScreen(t *testing.T) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	ovTestArea = mygo.Rectangle{X: 0, Y: 25, Width: 1280, Height: 600}
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.CardSizes = map[string]int{hotkey.Rewrite: 2} })
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: strings.Repeat("A goroutine is a lightweight thread managed by the Go runtime. ", 90)}
	a.overlaySync()
	if f := a.ov.frame; f.Y < ovTestArea.Y || f.Y+f.Height > ovTestArea.Y+ovTestArea.Height {
		t.Errorf("the card's window %+v is not inside the work area %+v", f, ovTestArea)
	}
}

// TestClosingTheCardEndsItsResize: a card closed in the middle of a resize
// leaves no resize behind, so the next card's first frame neither takes the
// half-dragged size nor saves it as the feature's.
func TestClosingTheCardEndsItsResize(t *testing.T) {
	a, _, _ := newTestApp(t)
	open := func() {
		a.answer = answerCard{open: true, kind: store.KindRewrite, text: "An answer."}
		a.overlaySync()
	}
	open()
	w := a.ov.w
	a.resizeCard(cardEdgeRight, 120, 0)
	a.closeAnswer()
	open()
	a.endCardResize() // the next card's first frame after the press
	if a.ov.w != w || len(a.settings.Get().Features.CardFrames) != 0 {
		t.Errorf("after a resize cut short: the card %d wide, want %d; saved %v", a.ov.w, w, a.settings.Get().Features.CardFrames)
	}
}

// TestCardNeverCutsItsText: in every state of the card, a finished
// answer's text fits a card with room, however short the estimate of its
// height: the card grows to its text as drawn. The estimate came out short
// of a translation with emoji, and the card cut its last line in half
// with no scroll bar (wall 176).
func TestCardNeverCutsItsText(t *testing.T) {
	a, _, _ := newTestApp(t)
	tt := cardTester(t, a)
	a.measureHook = func(key ovSized) (float32, float32) {
		w, h := guessText(key)
		return w, h * 0.7
	}
	for _, st := range cardSteps() {
		st.apply(a)
		for range 3 {
			a.overlaySync()
			tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
			frames(tt)
		}
		v := a.cachedCard()
		if a.ov.mode != ovAnswer || sessionCardGrowing(&v) {
			continue
		}
		if a.ov.ui.cardScroll.MaxY > 1 && !a.ov.layout.CardScrolls {
			t.Errorf("%s: %g of the text is past a card %d high with room to grow", st.name, a.ov.ui.cardScroll.MaxY, a.ov.h)
		}
	}
}

// TestFinishedCardScrollsPastItsBody: a finished answer taller than its
// body scrolls, so its last line can be reached; clipped, it could not be
// (wall 176). Only an answer being written clips (#3836 feedback).
func TestFinishedCardScrollsPastItsBody(t *testing.T) {
	a, _, _ := newTestApp(t)
	local := sessionOverlayLocal{Overlay: &sessionOverlayLocalUI{}, Card: &answerCardUI{}}
	card := &sessionCardViewState{ID: "c", Blocks: []sessionCardBlock{{Kind: sessionCardBody, Text: cardLong}}}
	tt := ui.NewTester(func(c *ui.Context) {
		cardBody(c, "s", card, 60, layout.CardPadX, sessionOverlayLayout{Width: layout.AnswerW, Alpha: 1}, false, a, local, nil)
	}, 400, 300)
	frames(tt)
	if local.Overlay.cardScroll.MaxY <= 0 {
		t.Fatal("a finished answer past its body does not scroll")
	}
}

// TestCardResizesFromEveryEdgeAndCorner drives the same handles as the native
// card: a held edge resizes and reflows the card, and letting go saves the
// size for the next card of that feature.
func TestCardResizesFromEveryEdgeAndCorner(t *testing.T) {
	for _, test := range []struct {
		name  string
		edges uint8
		dx    float32
		dy    float32
	}{
		{name: "right", edges: cardEdgeRight, dx: 50},
		{name: "left", edges: cardEdgeLeft, dx: -50},
		{name: "top", edges: cardEdgeTop, dy: 50},
		{name: "bottom", edges: cardEdgeBottom, dy: 50},
		{name: "corner", edges: cardEdgeRight | cardEdgeBottom, dx: 50, dy: 50},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			open := func() {
				a.answer = answerCard{open: true, kind: store.KindRewrite, text: strings.Repeat("A goroutine is a lightweight thread. ", 6)}
				a.overlaySync()
			}
			open()
			tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
			frames(tt)
			tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
			frames(tt)
			w, h := a.ov.w, a.ov.h
			x, y := float32(layout.Pad+w/2), float32(layout.Pad+h/2)
			if test.edges&cardEdgeLeft != 0 {
				x = float32(layout.Pad + 2)
			}
			if test.edges&cardEdgeRight != 0 {
				x = float32(layout.Pad + w - 2)
			}
			if test.edges&cardEdgeTop != 0 {
				y = float32(layout.Pad + 2)
			}
			if test.edges&cardEdgeBottom != 0 {
				y = float32(layout.Pad + h - 2)
			}
			wantW, wantH := w, h
			if test.edges&cardEdgeLeft != 0 {
				wantW = w - int(test.dx)
			}
			if test.edges&cardEdgeRight != 0 {
				wantW = w + int(test.dx)
			}
			if test.edges&cardEdgeTop != 0 {
				wantH = h - int(test.dy)
			}
			if test.edges&cardEdgeBottom != 0 {
				wantH = h + int(test.dy)
			}

			tt.Press(x, y)
			tt.Move(x+test.dx/2, y+test.dy/2)
			frames(tt)
			tt.Move(x+test.dx, y+test.dy)
			frames(tt)
			if a.ov.w != wantW || a.ov.h != wantH {
				t.Fatalf("held at %dx%d, want %dx%d", a.ov.w, a.ov.h, wantW, wantH)
			}
			tt.Release(x+test.dx, y+test.dy)
			frames(tt)
			got := a.settings.Get().Features.CardFrames[hotkey.Rewrite]
			if got.W != wantW || test.edges&(cardEdgeTop|cardEdgeBottom) != 0 && got.H != wantH {
				t.Fatalf("saved %+v, want the dragged %dx%d", got, wantW, wantH)
			}
			a.closeAnswer()
			open()
			if a.ov.w != wantW {
				t.Errorf("next card is %d wide, want the saved %d", a.ov.w, wantW)
			}
		})
	}
}

// setCardSize sets a card's step in features.cardSizes, which only the settings file has now.
func (a *app) setCardSize(feature string, step int) {
	a.updateSettings(func(s *settings.Settings) {
		delete(s.Features.CardFrames, feature)
		s.Features.CardSizes = map[string]int{feature: step}
	})
	a.overlayRestyle()
}
