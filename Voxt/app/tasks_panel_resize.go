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
func (taskCardWindow) sizeKey() string { return "task" }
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
