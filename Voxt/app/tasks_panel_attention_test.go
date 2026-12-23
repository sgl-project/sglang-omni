package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func TestTaskPanelBackgroundRequest(t *testing.T) {
	for _, scenario := range []string{"permission", "question", "typing", "new draft", "answering", "folded"} {
		t.Run(scenario, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			first, second := r.begin("first"), r.begin("second")
			a.panelShowTask(first.id)
			ask := harness.Ask{ID: "q", Questions: []harness.Question{{ID: "city", Text: "Which city?"}}}
			switch scenario {
			case "permission":
				ask = harness.Ask{ID: "p", Step: harness.Step{ID: "w", Tool: "write", Input: `{"file_path":"/tmp/report.txt"}`}}
			case "typing":
				a.tasksUI.draft = "only for first"
				a.editTaskDraft(first.id)
			case "new draft":
				a.newPanelTask()
			case "answering":
				r.change(first, func(s *harness.Snapshot) {
					s.State, s.Asks = harness.Asking, []harness.Ask{ask}
				})
				a.panelTaskKey()
			case "folded":
				a.panelFold()
			}
			before, draft, to := a.panel, a.currentTaskDraft(), a.tasks.to
			request := func(s *harness.Snapshot) {
				s.State, s.Asks = harness.Asking, []harness.Ask{ask}
			}
			r.change(second, request)
			if scenario != "folded" {
				if !a.panel.open || a.panel.current != before.current || a.panel.keyed != before.keyed ||
					a.panel.draft != before.draft || a.currentTaskDraft() != draft || a.tasks.to != to {
					t.Fatal("a background request interrupted input")
				}
				return
			}
			if !a.panelVisible() || !a.panel.open || a.panel.current != second.id || a.panel.keyed {
				t.Fatal("expected the new request to open without taking keyboard focus")
			}
			a.panelFold()
			r.change(second, request)
			if a.panel.open {
				t.Fatal("the same request reopened after dismissal")
			}
		})
	}
}

func TestTaskPanelCapsuleOrder(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	one, two, three, four := r.begin("report"), r.begin("notes"), r.begin("bills"), r.begin("files")
	answer(a, one, "ready")
	answer(a, two, "ready")
	check := func(item *taskItem, text, hint string) {
		t.Helper()
		frames(r.tt)
		c := r.view().Capsule
		if a.panel.open || c.Text != text || c.Hint != hint || a.taskListening() != item.id {
			t.Fatalf("want folded %q %q, got %+v on %q", text, hint, c, a.taskListening())
		}
	}
	check(two, "notes · Done", "+1")
	r.change(three, func(s *harness.Snapshot) {
		s.State, s.Ended = harness.Failed, time.Now()
	})
	check(three, "bills · Failed", "")
	r.change(four, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "ok"}}
	})
	if !a.panel.open || a.panel.current != four.id || a.panel.keyed {
		t.Fatal("pending permission did not open safely")
	}
	a.panelFold()
	check(four, "files · Needs your OK", "")
	r.change(four, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Working, nil
	})
	for _, item := range []*taskItem{three, two, one} {
		frames(r.tt)
		click(t, r.tt, r.view().Capsule.Text)
		if !a.panel.open || a.panel.current != item.id {
			t.Fatal("capsule opened the wrong task")
		}
		a.panelFold()
	}
	check(four, "files · Working", "")
	a.panelShowTask(four.id)
	answer(a, four, "shown in the open card")
	a.panelFold()
	check(four, "files · Done", "")
	a.newPanelTask()
	a.tasksUI.draft = "continue tomorrow"
	a.panelFold()
	checkDraft := r.view().Capsule
	if checkDraft.Text != "Draft" || a.taskListening() != "" {
		t.Fatalf("draft lost its own capsule: %+v", checkDraft)
	}
}

func TestTaskPanelRequestFollowUps(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("report")
	run := (*r.runs)[0]
	for i, id := range []string{"first", "second", "third"} {
		if i > 0 {
			click(t, r.tt, "Close")
		}
		step := harness.Step{ID: id, Tool: "write", Detail: "report.txt", Input: `{"file_path":"/tmp/report.txt"}`}
		r.change(item, func(s *harness.Snapshot) {
			s.State, s.Asks = harness.Asking, []harness.Ask{{ID: id, Step: step}}
		})
		if !a.panel.open || a.panel.keyed {
			t.Fatal("request must open without taking focus")
		}
		a.panelFocused(true)
		frames(r.tt)
		click(t, r.tt, "Don't allow")
		if run.did[len(run.did)-1] != "refuse "+id {
			t.Fatal(run.did)
		}
		step.Denied = true
		r.change(item, func(s *harness.Snapshot) {
			s.State, s.Asks = harness.Working, nil
			s.Steps = append(s.Steps, step)
		})
		a.panelFocused(true)
		frames(r.tt)
		mic, ok := r.tt.Find("Record")
		if !ok {
			t.Fatal("missing follow-up")
		}
		r.tt.ClickAt(mic.X+10, mic.Y-25)
		frames(r.tt)
		r.tt.Type(id)
		frames(r.tt)
		if v := r.view(); v.Card.Status != "Denied · file not written" || v.Capsule.Text != "report · Denied" {
			t.Fatalf("before send: %q / %q", v.Card.Status, v.Capsule.Text)
		}
		if i == 2 {
			r.key(ui.Cmd, ui.KeyPeriod)
			if run.did[len(run.did)-1] != "stop" || a.tasksUI.draft != id || len(run.said) != i+1 {
				t.Fatalf("stop while typing: %v %q", run.did, a.tasksUI.draft)
			}
		}
		click(t, r.tt, "Send")
		if v := r.view().Card; v.Status != "Working" || v.Step != "" || len(v.Details) != i+1 || v.Details[0] != "Denied: report.txt" {
			t.Fatalf("after send: %q / %q / %v", v.Status, v.Step, v.Details)
		}
		if !a.panel.open || a.panel.current != item.id || !r.has("Stop") || len(run.said) != i+2 {
			t.Fatalf("%s: open=%t stop=%t sent=%v", id, a.panel.open, r.has("Stop"), run.said)
		}
	}
}

func TestTaskPanelPointerTarget(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first, second := r.begin("first"), r.begin("second")
	b, ok := r.tt.Find(r.view().Capsule.Text)
	if !ok {
		t.Fatal("missing capsule")
	}
	r.tt.Move(b.X+b.W/2, b.Y+b.H/2)
	frames(r.tt)
	if !a.panel.hover || a.panel.current != second.id {
		t.Fatalf("before hover=%t target=%q bounds=%v", a.panel.hover, r.view().Capsule.Text, b)
	}
	answer(a, first, "ready")
	frames(r.tt)
	if !a.panel.hover || a.taskListening() != second.id || r.view().Capsule.Text != "second · Working" {
		t.Fatalf("target changed under pointer: hover=%v %+v", a.panel.hover, r.view().Capsule)
	}
	r.tt.Move(0, 0)
	frames(r.tt)
	if a.panel.open || a.taskListening() != first.id || r.view().Capsule.Text != "first · Done" {
		t.Fatalf("stale capsule after exit: %+v", r.view().Capsule)
	}
}

func TestTaskPanelStopControl(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("report")
	r.a.panelShowTask(item.id)
	frames(r.tt)
	b, ok := r.tt.Find("Stop")
	if !ok || b.W != b.H || b.W < 24 {
		t.Fatalf("missing or undersized Stop control: %+v", b)
	}
	r.tt.Move(b.X+b.W/2, b.Y+b.H/2)
	frames(r.tt)
	r.tt.Advance(time.Second)
	if !hasExact(r.tt, "Stop task (⌘.)") {
		t.Fatalf("missing shortcut hint: %q", r.tt.Texts())
	}
	run := (*r.runs)[0]
	run.did = nil
	r.tt.ClickAt(b.X+b.W/2, b.Y+b.H/2)
	frames(r.tt)
	if len(run.did) != 1 || run.did[0] != "stop" || !r.a.panel.open {
		t.Fatalf("expected one stop on the open card, got %v", run.did)
	}
}

func TestTaskPanelResizeAfterClickFrame(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("find the date")
	answer(a, item, "12 December")
	frames(r.tt)
	for _, label := range []string{"Result ready", "Close"} {
		open, frame := a.panel.open, a.panelFrame()
		var pending []func()
		a.postQueue = func(f func()) { pending = append(pending, f) }
		click(t, r.tt, label)
		a.postQueue = nil
		if a.panel.open != open || a.panelFrame() != frame {
			t.Fatalf("%s resized the window while drawing the old content", label)
		}
		for _, f := range pending {
			f()
		}
		frames(r.tt)
		if a.panel.open == open || a.panelFrame() == frame || a.panel.current != item.id {
			t.Fatalf("%s did not switch the same task after the frame", label)
		}
	}
}

func TestTaskPanelDragRegions(t *testing.T) {
	for _, region := range []string{"status", "body", "footer", "active tab", "other tab", "selectable reply"} {
		t.Run(region, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			a.panel.win.area = mygo.Rectangle{Width: 1500, Height: 1000}
			first, second := r.begin("first report"), r.begin("second report")
			answer(a, second, "Some selectable words.")
			a.panelShowTask(second.id)
			frames(r.tt)
			center := func(text string) (float32, float32) {
				b, ok := r.tt.Find(text)
				if !ok {
					t.Fatalf("missing %q in %v", text, r.tt.Texts())
				}
				return b.X + b.W/2, b.Y + b.H/2
			}
			x, y := center("Result ready")
			switch region {
			case "body":
				x, y = 128, y+35
			case "footer":
				_, y = center("Record")
				x = 222
			case "active tab":
				x, y = center("2 second report")
			case "other tab":
				x, y = center("1 first report")
			case "selectable reply":
				x, y = center("Some selectable words.")
			}
			before := a.panelFrame()
			r.tt.Press(x, y)
			frames(r.tt)
			r.tt.Move(x+12, y-4)
			frames(r.tt)
			r.tt.Release(x+12, y-4)
			frames(r.tt)
			want := before
			if region != "selectable reply" {
				want.X += 12
				want.Y -= 4
			}
			if got := a.panelFrame(); got != want || !a.panel.open || a.panel.current != second.id {
				t.Fatalf("drag at %v,%v: got %v want %v, task changed=%v", x, y, got, want, a.panel.current != second.id)
			}
			if region == "other tab" {
				click(t, r.tt, "1 first report")
				if a.panel.current != first.id {
					t.Fatal("click did not switch tabs")
				}
			}
		})
	}
}

func TestTaskPanelQuietReminders(t *testing.T) {
	for _, mode := range []string{"folded", "answering", "recording", "other notice", "stopping"} {
		t.Run(mode, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			item := r.begin("check a page")
			request := func(s *harness.Snapshot) {
				s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "pending", Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"read","url":"https://example.org/"}`}}}
			}
			r.change(item, request)
			switch mode {
			case "folded":
				a.panelFold()
				r.change(item, request)
				if a.panel.open {
					t.Fatal("reopened a dismissed request")
				}
			case "answering":
				a.panelTaskKey()
			case "recording":
				a.sess.State = session.Recording
			case "other notice":
				a.showNotice(sessionNotice{text: "important", hold: 3 * panelRemind})
			case "stopping":
				item.snap.State = harness.Stopping
			}
			before, actions := a.noticeSeq, len((*r.runs)[0].did)
			r.wait(panelRemind)
			if a.noticeSeq != before || len((*r.runs)[0].did) != actions {
				t.Fatal("interrupted input or decided a permission", a.notice, (*r.runs)[0].did)
			}
			if mode == "recording" {
				a.sess.State = session.Done
				r.wait(time.Second)
				if a.noticeSeq != before+1 {
					t.Fatal("lost pending reminder after recording")
				}
			}
			if mode == "folded" {
				r.change(item, func(s *harness.Snapshot) { s.Asks = []harness.Ask{{ID: "next"}} })
				if !a.panel.open {
					t.Fatal("a different request must still open")
				}
			}
		})
	}
}
