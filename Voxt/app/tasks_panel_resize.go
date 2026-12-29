package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The task card has its own saved size. Folding it only measures the capsule.
type taskCardWindow struct{ *app }

func (c taskCardWindow) resizing() *cardResize { return &c.panel.win.resize }
func (c taskCardWindow) face() (mygo.Rectangle, int, int) {
	w, h := c.panelFace()
	return c.panelFrame(), w, h
}
func (c taskCardWindow) minFace() (int, int) {
	w := 360
	if c.prefs.Features.SessionsOn {
		w = layout.AnswerW
	}
	// Keep room for recipients and the message above the fixed send controls,
	// including while dragging and when restoring a smaller saved size.
	if item := c.task(c.panel.current); item != nil && len(item.snap.Asks) > 0 {
		ask := item.snap.Asks[0]
		if ask.Mail != nil || ask.Step.Tool == "send_mail" || ask.Step.Tool == "send_email" {
			return w, 540
		}
	}
	// Setup and consent need room even when the user saved a small draft.
	if !c.prefs.Features.TaskTold || c.tasks.missing || c.tasks.noKey || c.tasks.setup.busy || c.tasks.problem != nil {
		return w, 480
	}
	if c.panel.current != "" || c.sharedSessionFace() {
		return w, 360
	}
	h := panelDraftH
	if c.tasks.selection.Text != "" {
		h += 64
	}
	return w, h
}
func (taskCardWindow) sizeKey() string { return "task" }
func (c taskCardWindow) placed(window mygo.Rectangle) {
	c.keepVoicePlace(window, c.panel.win.area, !c.voiceOpensDown(c.panel.win.area), false)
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
	if moved {
		a.releaseVoice()
	}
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
	d, from := pw.drag, pw.area
	frame := d.move(dx, dy, cursor, nearest != nil)
	if !d.moved {
		return
	}
	if nearest != nil {
		// A wide card can still overlap the old display when the pointer crosses.
		pw.area = a.screenArea(nearest(cursor))
	}
	// The saved size can fit the old display but not the new one. Keep the
	// actual origin under the pointer and clamp using the destination size.
	w, h := a.panelFace()
	frame.Width, frame.Height = w+2*layout.Pad, h+2*layout.Pad
	frame = a.onScreen(frame, pw.area)
	if frame.X == pw.frame.X && frame.Y == pw.frame.Y {
		return
	}
	a.holdVoice(frame, from, pw.area)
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
