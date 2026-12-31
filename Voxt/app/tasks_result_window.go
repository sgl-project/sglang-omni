package main

import (
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// One transient window for recent replies. Its lifetime is independent of
// the panel selection, unread state and keyboard focus.
type taskResultNotice struct {
	win        *mygo.Window
	frame      mygo.Rectangle
	scale      float64
	drag       *taskPanelDrag
	rows       []taskResultRow
	scroll     taskResultScroll
	hovered    bool
	remaining  time.Duration
	deadline   time.Time
	generation uint64
}

func (a *app) addTaskResult(item *taskItem) {
	n := &a.panel.result
	row := taskResultRow{id: item.id, title: oneLine(item.title()), failed: item.snap.State == harness.Failed}
	row.empty = !row.failed && !taskGives(item.snap)
	if row.failed {
		row.detail = taskFailure(i18n.CurrentTranslator(), item.snap, item.model.Provider != "").Text
	} else if row.empty && !item.private {
		row.detail = i18n.T("No final reply")
	} else if !item.private {
		row.detail, _, _ = strings.Cut(strings.TrimSpace(item.snap.Result), "\n")
	}
	if item.private {
		row.title = ""
	}
	// Newest first. Anchor the row under the pointer while reading older replies.
	previous := slices.IndexFunc(n.rows, func(r taskResultRow) bool { return r.id == item.id })
	if previous >= 0 {
		n.rows = slices.Delete(n.rows, previous, previous+1)
	}
	if n.hovered && n.scroll.Y > 0 && (previous < 0 || float32(previous*resultStride) > n.scroll.Y) {
		n.scroll.Y += resultStride
	} else if !n.hovered {
		n.scroll.Y = 0
	}
	n.rows = slices.Insert(n.rows, 0, row)
	n.remaining = 3 * time.Second
	if slices.ContainsFunc(n.rows, func(r taskResultRow) bool { return r.failed }) {
		n.remaining = 6 * time.Second
	}
	a.armTaskResult()
	a.drawTaskResults()
}

func (a *app) armTaskResult() {
	n := &a.panel.result
	n.generation++
	if n.hovered {
		return
	}
	gen := n.generation
	n.deadline = a.now().Add(n.remaining)
	a.later(n.remaining, func() {
		if gen == n.generation {
			a.clearTaskResults()
		}
	})
}

func (a *app) hoverTaskResult(over bool) {
	n := &a.panel.result
	if len(n.rows) == 0 || n.hovered == over {
		return
	}
	n.hovered = over
	if over {
		n.remaining = max(0, n.deadline.Sub(a.now()))
	}
	a.armTaskResult()
}

func (a *app) dismissTaskResults() {
	gen := a.panel.result.generation
	a.post(func() {
		if a.panel.result.generation == gen {
			a.clearTaskResults()
		}
	})
}

func (a *app) openTaskResult(id string) {
	a.post(func() {
		if slices.ContainsFunc(a.panel.result.rows, func(row taskResultRow) bool { return row.id == id }) {
			a.panelShowTask(id)
			a.pruneTaskResults()
		}
	})
}

func (a *app) pruneTaskResults() {
	n := &a.panel.result
	if len(n.rows) == 0 {
		return
	}
	if !a.prefs.Features.TasksOn || a.prefs.Features.TaskCapsule || a.quitting || a.tasksWatched() {
		a.clearTaskResults()
		return
	}
	before := len(n.rows)
	n.rows = slices.DeleteFunc(n.rows, func(row taskResultRow) bool {
		item := a.task(row.id)
		return item == nil || !slices.Contains(a.panel.ids, row.id) || item.snap.State != harness.Waiting && item.snap.State != harness.Failed || a.panel.current == row.id && a.panel.open && a.panelVisible()
	})
	if len(n.rows) == 0 {
		a.clearTaskResults()
	} else if len(n.rows) != before {
		a.drawTaskResults()
	}
}

func (a *app) clearTaskResults() {
	n := &a.panel.result
	n.rows = nil
	n.scroll = taskResultScroll{}
	n.frame = mygo.Rectangle{}
	n.drag = nil
	n.hovered = false
	n.generation++
	if n.win != nil {
		n.win.Hide()
	}
}

func (a *app) destroyTaskResults() {
	n := &a.panel.result
	a.clearTaskResults()
	if n.win != nil {
		n.win.Destroy()
		n.win = nil
	}
}

func taskResultFrame(area mygo.Rectangle, count int) mygo.Rectangle {
	w := min(336, max(1, area.Width-32)) + 2*layout.Pad
	h := min(min(count, resultVisible)*resultStride-resultGap, max(1, area.Height-32))
	return mygo.Rectangle{X: area.X + area.Width - 16 + layout.Pad - w, Y: area.Y + 16 - layout.Pad, Width: w, Height: h + 2*layout.Pad}
}

func (a *app) dragTaskResult(dx, dy float32) {
	n := &a.panel.result
	native := a.overlayNative()
	var cursor mygo.Point
	if native {
		cursor = overlayCursor()
	}
	if n.drag == nil {
		n.drag = &taskPanelDrag{from: n.frame, start: cursor}
	}
	frame := n.drag.move(dx, dy, cursor, native)
	if !n.drag.moved {
		return
	}
	area := ovTestArea
	if native {
		area = mygo.Screen.DisplayNearestPoint(cursor).WorkArea
	}
	frame.Height = n.frame.Height
	frame = a.onScreen(frame, area)
	if frame != n.frame {
		n.frame = frame
		if n.win != nil {
			n.win.SetPosition(frame.X, frame.Y)
		}
	}
}

func (a *app) endTaskResultDrag() bool {
	n := &a.panel.result
	moved := n.drag != nil && n.drag.moved
	n.drag = nil
	return moved
}

func (a *app) drawTaskResults() {
	n := &a.panel.result
	if len(n.rows) == 0 {
		return
	}
	area := a.overlayArea()
	scale := a.prefs.Appearance.Scale
	if n.frame.Width > 0 && a.overlayNative() {
		area = mygo.Screen.DisplayMatching(scaledCardFrame(n.frame, n.scale)).WorkArea
	}
	frame := taskResultFrame(overlayLayoutArea(area, scale), len(n.rows))
	// Keep the current stack where it was dragged until all rows go away.
	if n.frame.Width > 0 {
		frame.X, frame.Y = n.frame.X, n.frame.Y
	} else {
		// The 16-DIP inset belongs to the screen, outside the scaled content.
		pad := scaledCardFrame(mygo.Rectangle{Width: layout.Pad}, scale).Width
		frame.X = area.X + area.Width - 16 + pad - scaledCardFrame(frame, scale).Width
		frame.Y = area.Y + 16 - pad
	}
	frame = a.onScreen(frame, area)
	resize := n.frame != frame || n.scale != scale
	n.frame, n.scale = frame, scale
	if !a.overlayNative() {
		return
	}
	if n.win == nil {
		content := taskResultsContent(func() []taskResultRow { return n.rows }, &n.scroll, a, func() meetingOverlayFaceStyle {
			return meetingOverlayFaceStyle{alpha: layout.FaceAlpha(a.prefs.Overlay.Opacity), palette: a.prefs.Appearance.Palette, cardTint: a.prefs.Appearance.CardTint, dark: a.prefs.Overlay.Dark, scale: a.prefs.Appearance.Scale}
		})
		scaled := scaledCardFrame(frame, scale)
		opts := floatingWindowOptions("Voxt", scaled.Width, scaled.Height, content)
		opts.HoverWhileInactive = true
		n.win = mygo.NewWindow(opts)
	}
	if resize {
		n.win.SetContentBounds(scaledCardFrame(frame, scale))
	}
	n.win.SetContentProtection(true)
	n.win.Invalidate()
	showFloating(n.win, frame.X, frame.Y)
}
