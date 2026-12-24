package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The task card has its own saved size, or Rewrite's with sessions on
// (sizeKey). Folding it only measures the capsule.
type taskCardWindow struct{ *app }

func (c taskCardWindow) resizing() *cardResize { return &c.panel.win.resize }
func (c taskCardWindow) face() (mygo.Rectangle, int, int) {
	w, h := c.panelFace()
	return c.panelFrame(), w, h
}
func (c taskCardWindow) minFace() (int, int) {
	// Setup and consent need room even when the user saved a small draft.
	if !c.prefs.Features.TaskTold || c.tasks.missing || c.tasks.noKey || c.tasks.setup.busy || c.tasks.problem != nil {
		return 360, 480
	}
	if c.panel.current != "" {
		return 360, 360
	}
	h := panelDraftH
	if c.tasks.selection.Text != "" {
		h += 64
	}
	return 360, h
}

// sizeKey: with sessions on, the session row switches between this card and
// the Rewrite card, so both keep one size and the window does not jump.
func (c taskCardWindow) sizeKey() string {
	if c.prefs.Features.SessionsOn {
		return string(store.KindRewrite)
	}
	return "task"
}
func (c taskCardWindow) placed(window mygo.Rectangle) {
	w, h := c.panelFace()
	anchor := layout.Frame(c.panel.win.area, c.prefs.Overlay, w, h)
	c.ov.cardDragged.x, c.ov.cardDragged.y = window.X-anchor.X, window.Y-anchor.Y
	c.ov.cardDraggedSet = true
}
func (c taskCardWindow) sync() { c.syncTaskPanel() }

func (a *app) resizeTaskCard(edges uint8, dx, dy float32) {
	a.resizeCardBy(taskCardWindow{a}, edges, dx, dy)
}

func (a *app) endTaskResize() { a.endCardResizeOf(taskCardWindow{a}) }

// MyGo ignores DragWindow on a clickable button. Track the press until
// release so moving a tab or capsule cannot also activate it.
type taskPanelDrag struct {
	open   bool
	from   mygo.Rectangle
	start  mygo.Point
	dx, dy float32
	moved  bool
}

func (a *app) endTaskPanelDrag() bool {
	pw := &a.panel.win
	moved := pw.drag != nil && pw.drag.moved
	pw.drag = nil
	return moved
}

func (a *app) dragTaskPanel(dx, dy float32) {
	if a.overlayNative() {
		a.dragTaskPanelAt(dx, dy, mygo.Screen.DisplayNearestPoint)
		return
	}
	a.dragTaskPanelAt(dx, dy, nil)
}

func (a *app) dragTaskPanelAt(dx, dy float32, nearest func(mygo.Point) mygo.Display) {
	var cursor mygo.Point
	if nearest != nil {
		cursor = overlayCursor()
	}
	pw := &a.panel.win
	if pw.drag == nil {
		pw.drag = &taskPanelDrag{open: a.panel.open, from: a.panelFrame()}
		if nearest != nil {
			pw.drag.start = cursor
		}
	}
	d := pw.drag
	frame := d.move(dx, dy, cursor, nearest != nil)
	if !d.moved {
		return
	}
	if nearest != nil {
		// A wide card can still overlap the old display when the pointer crosses.
		pw.area = nearest(cursor).WorkArea
	}
	frame = a.onScreen(frame, pw.area)
	if frame.X == pw.frame.X && frame.Y == pw.frame.Y {
		return
	}
	taskCardWindow{a}.placed(frame)
	a.syncTaskPanel()
}

// Both task windows use the same click tolerance and screen coordinates.
func (d *taskPanelDrag) move(dx, dy float32, cursor mygo.Point, native bool) mygo.Rectangle {
	d.dx += dx
	d.dy += dy
	x, y := int(d.dx), int(d.dy)
	if native {
		// Screen coordinates stay stable as the window follows the pointer.
		x, y = cursor.X-d.start.X, cursor.Y-d.start.Y
	}
	if !d.moved && x*x+y*y < 16 {
		return d.from
	}
	d.moved = true
	frame := d.from
	frame.X += x
	frame.Y += y
	return frame
}
