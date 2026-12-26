package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func TestTaskResultNotice(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	item := r.begin("weather")
	answer(a, item, "Sunny\nFull forecast")
	n := &a.panel.result
	if len(n.rows) != 1 || n.rows[0].detail != "Sunny" || a.panelVisible() || a.panel.keyed || !item.unseen {
		t.Fatalf("notice %+v, open %t", n, a.panel.open)
	}
	area := mygo.Rectangle{X: -1600, Y: 32, Width: 1600, Height: 900}
	frame := taskResultFrame(area, 1)
	if frame.X+frame.Width-layout.Pad != -16 || frame.Y+layout.Pad != 48 {
		t.Fatal(frame)
	}
	tt := ui.NewTester(func(c *ui.Context) { taskResultsView(c, n.rows, a, meetingOverlayFaceStyle{alpha: 0.9}, &n.scroll) }, frame.Width, frame.Height)
	frames(tt)
	r.wait(time.Second)
	tt.Move(float32(frame.Width/2), float32(frame.Height/2))
	frames(tt)
	r.wait(5 * time.Second)
	if !n.hovered || len(n.rows) != 1 {
		t.Fatal("expired on hover")
	}
	tt.Move(-10, -10)
	frames(tt)
	r.wait(1900 * time.Millisecond)
	if len(n.rows) != 1 {
		t.Fatal("did not preserve remaining time")
	}
	r.wait(100 * time.Millisecond)
	if len(n.rows) != 0 || a.panelVisible() || !item.unseen {
		t.Fatalf("after timeout: rows=%v hovered=%v unread=%v", n.rows, n.hovered, item.unseen)
	}
	r.change(item, func(s *harness.Snapshot) { s.State = harness.Failed; s.Reason = harness.ReasonNetwork })
	if len(n.rows) != 1 || !n.rows[0].failed || n.rows[0].detail == "" {
		t.Fatalf("failure %+v", n)
	}
	r.wait(5 * time.Second)
	if len(n.rows) != 1 {
		t.Fatal("failure expired early")
	}
	frames(tt)
	tt.Move(float32(frame.Width/2), float32(frame.Height/2))
	frames(tt)
	if b, ok := tt.Find("Close"); !ok || b.X < float32(frame.Width)/2 || b.Y > layout.Pad {
		t.Fatalf("close not at top right: %v", b)
	}
	click(t, tt, "Close")
	if len(n.rows) != 0 || a.panel.open || a.task(item.id) == nil || !item.unseen {
		t.Fatal("close changed the task")
	}
}

func TestTaskResultOpen(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	first, second := r.begin("weather"), r.begin("news")
	answer(a, first, "Sunny")
	r.wait(2 * time.Second)
	answer(a, second, "Today")
	r.wait(time.Second)
	n := &a.panel.result
	if len(n.rows) != 2 {
		t.Fatalf("group lost: %+v", n.rows)
	}
	frame := taskResultFrame(mygo.Rectangle{Width: 1440, Height: 900}, 2)
	tt := ui.NewTester(func(c *ui.Context) { taskResultsView(c, n.rows, a, meetingOverlayFaceStyle{alpha: 0.9}, &n.scroll) }, frame.Width, frame.Height)
	frames(tt)
	click(t, tt, "Sunny")
	if !a.panel.open || a.panel.current != first.id || len(n.rows) != 1 || n.rows[0].id != second.id {
		t.Fatalf("open=%v current=%q rows=%+v", a.panel.open, a.panel.current, n.rows)
	}
	a.panelShowTask(second.id)
	if len(n.rows) != 0 {
		t.Fatal("viewed task still advertised")
	}
	r.change(second, func(s *harness.Snapshot) { s.State = harness.Failed })
	if len(n.rows) != 0 {
		t.Fatal("duplicate notice on visible task")
	}
	a.panelFold()
	a.setTaskCapsule(true)
	r.change(first, func(s *harness.Snapshot) { s.State = harness.Failed })
	if len(n.rows) != 0 {
		t.Fatal("duplicate notice with capsule")
	}
}

func TestTaskResultExpiry(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	item := r.begin("private request")
	item.private = true
	answer(a, item, "private reply")
	n := &a.panel.result
	if len(n.rows) != 1 || n.rows[0].title != "" || n.rows[0].detail != "" {
		t.Fatal("private task preview")
	}
	r.wait(time.Second)
	r.change(item, func(s *harness.Snapshot) { s.State = harness.Failed })
	r.wait(6*time.Second - time.Millisecond)
	if len(n.rows) != 1 {
		t.Fatal("older timer cleared a new failure")
	}
	r.wait(time.Millisecond)
	if len(n.rows) != 0 {
		t.Fatal("failure persisted")
	}
	answer(a, item, "Another answer")
	a.setTaskCapsule(true)
	if len(n.rows) != 0 {
		t.Fatal("capsule and notice both visible")
	}
}

func TestTaskResultDrag(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	first, second := r.begin("weather"), r.begin("news")
	answer(a, first, "Sunny")
	n := &a.panel.result
	before := n.frame
	tt := ui.NewTester(func(c *ui.Context) { taskResultsView(c, n.rows, a, meetingOverlayFaceStyle{alpha: 0.9}, &n.scroll) }, before.Width, before.Height)
	frames(tt)
	b, ok := tt.Find("Sunny")
	if !ok {
		t.Fatal("no preview")
	}
	x, y := b.X+b.W/2, b.Y+b.H/2
	tt.Press(x, y)
	frames(tt)
	tt.Move(x-15, y+8)
	frames(tt)
	tt.Release(x-15, y+8)
	frames(tt)
	if n.frame.X != before.X-15 || n.frame.Y != before.Y+8 || a.panel.open || n.drag != nil {
		t.Fatalf("drag moved %v to %v, open=%v", before, n.frame, a.panel.open)
	}
	at := n.frame
	answer(a, second, "Today")
	if n.frame.X != at.X || n.frame.Y != at.Y || n.frame.Height <= at.Height {
		t.Fatalf("second result moved stack: %v", n.frame)
	}
	a.dismissTaskResults()
	r.change(first, func(s *harness.Snapshot) { s.State = harness.Failed })
	if n.frame != before {
		t.Fatalf("new stack did not start at top right: %v", n.frame)
	}
}

func TestTaskResultHistoryOff(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setKeepHistory(true)
	a.setTaskCapsule(false)
	item := r.begin("sample request")
	a.tasks.to = item.id
	a.tasksUI.draft = "pending follow-up"
	if !a.parkTaskDraft() {
		t.Fatal("park")
	}
	a.showTaskDraft(waitingTaskDraft{})
	a.tasks.to = ""
	answer(a, item, "sample answer")
	if len(a.panel.result.rows) != 1 || a.panel.result.rows[0].detail == "" {
		t.Fatal("missing initial notification")
	}
	// Hover pauses expiry. Changing privacy must still dismiss the preview.
	a.hoverTaskResult(true)
	a.setKeepHistory(false)
	if len(a.panel.result.rows) != 0 || a.panel.result.hovered {
		t.Error("history off left a task preview visible")
	}
	if a.task(item.id) != item || !item.private || item.waitingDraft == nil || item.waitingDraft.text != "pending follow-up" {
		t.Fatal("history off did not preserve the private draft")
	}
}

func TestTaskResultScroll(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setTaskCapsule(false)
	first := r.begin("weather")
	second := r.begin("news")
	third := r.begin("music")
	fourth := r.begin("shopping")
	fifth := r.begin("calendar")
	answer(a, first, "Sunny")
	answer(a, second, "Today")
	answer(a, third, "Playlist")
	n := &a.panel.result
	frame := n.frame
	answer(a, fourth, "Cart")
	if len(n.rows) != 4 || n.frame.Height != frame.Height || n.rows[0].id != fourth.id {
		t.Fatalf("unexpected stack: %+v %+v", n.rows, n.frame)
	}
	tt := ui.NewTester(func(c *ui.Context) { taskResultsView(c, n.rows, a, meetingOverlayFaceStyle{alpha: .8}, &n.scroll) }, frame.Width, frame.Height)
	frames(tt)
	for _, point := range [][2]float32{{120, layout.Pad + resultRowH + resultGap/2}, {float32(frame.Width - layout.Pad - 5), 110}} {
		x, y := point[0], point[1]
		before := n.frame
		tt.Press(x, y)
		frames(tt)
		tt.Move(x-20, y+4)
		frames(tt)
		tt.Release(x-20, y+4)
		frames(tt)
		if n.frame.X != before.X-20 || n.frame.Y != before.Y+4 || a.panel.open || n.scroll.Y != 0 {
			t.Fatalf("drag at %v: frame=%+v scroll=%v", point, n.frame, n.scroll.Y)
		}
	}
	tt.Move(120, 100)
	frames(tt)
	tt.Scroll(120, 100, 0, 800)
	frames(tt)
	r.wait(7 * time.Second)
	if n.scroll.Y != resultStride || len(n.rows) != 4 || a.panel.keyed {
		t.Fatalf("scroll=%+v rows=%d keyed=%t", n.scroll, len(n.rows), a.panel.keyed)
	}
	answer(a, fifth, "Tomorrow")
	frames(tt)
	if n.scroll.Y != 2*resultStride || n.rows[0].id != fifth.id {
		t.Fatalf("new reply moved reading position: %+v", n.scroll)
	}
	click(t, tt, "Sunny")
	if !a.panel.open || a.panel.current != first.id {
		t.Fatal("scrolled row did not open")
	}
}

func TestTaskNoticeWithoutFinalReply(t *testing.T) {
	r := newPanelRig(t)
	r.a.setTaskCapsule(false)
	item := r.begin("check the report")
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Waiting
		s.Said = []harness.Said{{Text: "Still checking"}}
	})
	rows := r.a.panel.result.rows
	if len(rows) != 1 || !rows[0].empty || rows[0].failed || rows[0].detail != "No final reply" {
		t.Fatalf("unexpected result notice: %+v", rows)
	}
}
