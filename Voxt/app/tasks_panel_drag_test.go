package main

import (
	"github.com/egoist/mygo"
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
