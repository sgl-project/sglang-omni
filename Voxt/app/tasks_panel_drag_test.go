package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"testing"
)

func TestTaskPanelDragAcrossDisplays(t *testing.T) {
	old := overlayCursor
	t.Cleanup(func() { overlayCursor = old })
	left := mygo.Rectangle{X: -1440, Y: -120, Width: 1440, Height: 900}
	right := mygo.Rectangle{Width: 1600, Height: 1000}
	nearest := func(p mygo.Point) mygo.Display {
		if p.X < 0 {
			return mygo.Display{WorkArea: left}
		}
		return mygo.Display{WorkArea: right}
	}
	for _, open := range []bool{false, true} {
		r := newPanelRig(t)
		a := r.a
		item := r.begin("report")
		a.panelShowTask(item.id)
		a.panel.open = open
		a.panel.win.area = right
		from := a.panelFrame()
		cursor := mygo.Point{X: from.X + 24, Y: from.Y + 24}
		overlayCursor = func() mygo.Point { return cursor }
		for _, x := range []int{from.X + 24, -1, -700, 1, from.X + 24} {
			cursor.X = x
			a.dragTaskPanelAt(0, 0, nearest)
			area := nearest(cursor).WorkArea
			want := from
			want.X = x - 24
			if got := a.panelFrame(); got != a.onScreen(want, area) || a.panel.win.area != area {
				t.Fatalf("open=%v cursor=%v frame=%v area=%v", open, cursor, got, a.panel.win.area)
			}
		}
		if !a.endTaskPanelDrag() || a.panelFrame() != from {
			t.Fatal("release did not keep the original position")
		}
	}
}

// TestTaskPanelDraggedOverTheEdge: the task card, held over the screen's
// edge, stays under the pointer while its task goes on and goes back on the
// screen once let go, as the answer card does. It read AppKit's frame, which
// trails a dragged window. A drag by one of its tabs moves the window itself.
func TestTaskPanelDraggedOverTheEdge(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.panelShowTask(r.begin("report").id)
	pw := &a.panel.win
	pw.area = ovTestArea
	pw.frame = a.panelFrame()
	start := pw.frame
	pw.w, pw.shown = new(mygo.Window), true // stands in for the window, which a test does not draw
	t.Cleanup(func() { pw.w, pw.shown = nil, false })

	appKit, server, down := start, start, true // AppKit still has the window where the drag started
	previousBounds, previousDown := overlayWindowBounds, overlayPointerDown
	overlayWindowBounds = func(_ draggedWindow, fromServer bool) mygo.Rectangle {
		if fromServer {
			return server
		}
		return appKit
	}
	overlayPointerDown = func() bool { return down }
	t.Cleanup(func() { overlayWindowBounds, overlayPointerDown = previousBounds, previousDown })

	server.X = ovTestArea.X - 200 // over the screen's left edge, the button still down
	pw.drag = &taskPanelDrag{open: true}
	a.syncTaskPanel()
	if a.hold.on {
		t.Error("a drag by a tab was read as a second drag of the window")
	}
	pw.drag = nil
	a.syncTaskPanel()
	if held := a.panelFrame(); held.X != server.X || held.Y != server.Y {
		t.Errorf("held over the edge at %+v, the card's frame is %+v", server, held)
	}

	appKit, down = server, false // let go there
	a.syncTaskPanel()
	if dropped := a.panelFrame(); a.hold.on || dropped.X != ovTestArea.X-layout.Pad {
		t.Errorf("let go over the edge: x %d, want %d back on the screen", dropped.X, ovTestArea.X-layout.Pad)
	}
}

// TestTaskPanelResizedOverTheEdge: a side of the task card dragged past the
// screen's edge leaves the other side where it is, as on the other cards,
// and the card goes back on the screen once let go.
func TestTaskPanelResizedOverTheEdge(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.panelShowTask(r.begin("report").id)
	area := mygo.Rectangle{Width: 1500, Height: 1000}
	a.panel.win.area = area
	from := a.panelFrame()
	from.X = area.Width - from.Width + layout.Pad // against the screen's right edge
	a.keepVoicePlace(from, area, !a.voiceOpensDown(area), false)
	from = a.panelFrame()

	a.resizeTaskCard(cardEdgeRight, 120, 0)
	if held := a.panelFrame(); held.X != from.X || held.Width != from.Width+120 {
		t.Errorf("resized by its right edge: %+v, want 120 wider with its left edge at %d", held, from.X)
	}
	a.endTaskResize()
	if frame := a.panelFrame(); frame.Width != from.Width+120 || frame.X+frame.Width != area.Width+layout.Pad {
		t.Errorf("let go: %+v, want it 120 wider and back on the screen", frame)
	}
}

func TestTaskPanelLockedTabDrag(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.panel.win.area = mygo.Rectangle{Width: 1500, Height: 1000}
	r.begin("first report")
	second := r.begin("second report")
	answer(a, second, "Some words.")
	a.panelShowTask(second.id)
	a.taskKeyPressed()
	a.panelListen()
	a.sess = session.Snapshot{ID: "voice", Task: true, State: session.Recording, StartedAt: r.clock, Target: panelNotes}
	frames(r.tt)
	if v := r.view(); v.Draft.Voice == nil || !v.Draft.Voice.Recording {
		t.Fatal("not recording")
	}
	for _, label := range []string{"1 first report", "2 second report"} {
		b, ok := r.tt.Find(label)
		if !ok {
			t.Fatalf("no %q in %v", label, r.tt.Texts())
		}
		x, y := b.X+b.W/2, b.Y+b.H/2
		want := a.panelFrame()
		r.tt.Press(x, y)
		frames(r.tt)
		r.tt.Move(x+12, y-4)
		frames(r.tt)
		r.tt.Release(x+12, y-4)
		frames(r.tt)
		want.X += 12
		want.Y -= 4
		click(t, r.tt, label)
		click(t, r.tt, label)
		if got := a.panelFrame(); got != want || a.panel.current != second.id || a.tasksUI.renameTaskID != "" || a.panel.win.drag != nil {
			t.Fatalf("%s got %v want %v current %q rename %q", label, got, want, a.panel.current, a.tasksUI.renameTaskID)
		}
	}
}

func TestTaskPanelDraftDivider(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("report")
	answer(a, item, "Ready.")
	a.panelShowTask(item.id)
	frames(r.tt)
	before := a.panelFrame()
	pos := func() float32 {
		b, ok := r.tt.Find("Resize follow-up input")
		if !ok {
			t.Fatalf("missing divider in %v", r.tt.Texts())
		}
		return b.Y + b.H/2
	}
	drag := func(dy float32) {
		y := pos()
		r.tt.Press(190, y)
		frames(r.tt)
		r.tt.Move(190, y+dy)
		frames(r.tt)
		r.tt.Release(190, y+dy)
		frames(r.tt)
		if a.panelFrame() != before || a.panel.win.drag != nil {
			t.Fatal("divider moved the window")
		}
	}
	start := pos()
	drag(-36)
	if got := pos(); got != start-36 {
		t.Fatalf("up from %v to %v draft %v measured %v", start, got, a.tasksUI.panelDraftHeight, a.tasksUI.panelDraftMeasured)
	}
	drag(18)
	if got := pos(); got != start-18 {
		t.Fatalf("down from %v to %v", start-36, got)
	}
	drag(-500)
	top := pos()
	if top >= start-36 || top < 72 {
		t.Fatalf("unexpected upper limit %v", top)
	}
	drag(500)
	if pos() <= start || a.tasksUI.panelDraftMeasured < 26 {
		t.Fatal("input collapsed")
	}
}
