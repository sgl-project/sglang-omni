package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

// draggedWindow is a window draggedBounds reads: *mygo.Window, or a test's fake.
type draggedWindow interface {
	ContentBounds() mygo.Rectangle
	NativeHandle() uintptr
}

// Tests fake both. With server, overlayWindowBounds asks the window server:
// AppKit's frame trails it while the user drags the window.
var (
	overlayPointerDown  = macx.MouseButtonDown
	overlayWindowBounds = func(w draggedWindow, server bool) mygo.Rectangle {
		if server {
			if frame, ok := macx.WindowServerFrame(w.NativeHandle()); ok {
				return mygo.Rectangle(frame)
			}
		}
		return w.ContentBounds()
	}
)

// overlayDragged takes where the user moved the overlay window to. OnMove posts
// it and each sync calls it first: a frame set from a stale place moves it back.
// A card resized from its left or top edge moves the window itself.
func (a *app) overlayDragged() {
	if a.ov.win == nil || !a.ov.shown || a.ov.resize.edges != 0 {
		return
	}
	a.cardDragged(a.ov.win, a.ov.frame, a.ov.area, a.overlayDraggedTo)
}

// cardDragged gives draggedTo where the user moved a card's window to, and
// keeps the place once they let go: Voxt's cards share one.
func (a *app) cardDragged(window draggedWindow, frame, area mygo.Rectangle, draggedTo func(mygo.Rectangle)) {
	bounds, moved, dragging := draggedBounds(window, frame, a.hold.on, area)
	if moved {
		draggedTo(bounds)
	}
	if !dragging {
		a.releaseVoice()
	}
}

// holdCard keeps a card's frame at bounds, in the area of the display it was
// dragged to, and reports whether that is another display.
func (a *app) holdCard(bounds mygo.Rectangle, frame, area *mygo.Rectangle) bool {
	from := *area
	*area = ovTestArea
	if a.overlayNative() {
		*area = a.screenArea(mygo.Screen.DisplayMatching(bounds))
		// Only the origin comes from the native move. The stored dimensions
		// are already in card units, unlike the window server's bounds.
		bounds.Width, bounds.Height = frame.Width, frame.Height
	}
	a.holdVoice(bounds, from, *area)
	frame.X, frame.Y = bounds.X, bounds.Y
	return from != *area
}

// draggedBounds is where window is, whether frame did not put it there, and
// whether the user is dragging it. The window server checks AppKit's late reports.
// macOS keeps a window below the menu bar: a frame above the work area
// (area) lands at its top, which is no drag (wall 180: a growing preview
// read it as one and jumped to the card's other side).
func draggedBounds(window draggedWindow, frame mygo.Rectangle, dragging bool, area mygo.Rectangle) (mygo.Rectangle, bool, bool) {
	down := overlayPointerDown()
	bounds := overlayWindowBounds(window, false)
	if down || dragging || bounds.X != frame.X || bounds.Y != frame.Y {
		bounds = overlayWindowBounds(window, true)
	}
	kept := !dragging && bounds.X == frame.X && frame.Y < area.Y && bounds.Y == area.Y
	moved := !kept && (bounds.X != frame.X || bounds.Y != frame.Y)
	return bounds, moved, down && (dragging || moved)
}
