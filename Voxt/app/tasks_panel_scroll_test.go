package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskPanelLongInstruction(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin(strings.Repeat("Save the report in a file. ", 40))
	click(t, r.tt, r.view().Capsule.Text)
	check := func(label, above, below string) {
		t.Helper()
		top, foundTop := r.tt.Find(above)
		box, found := r.tt.Find(label)
		bottom, foundBottom := r.tt.Find(below)
		if !foundTop || !found || !foundBottom || box.H == 0 || box.Y < top.Y+top.H || box.Y+box.H > bottom.Y {
			t.Errorf("%q out of sight: %+v between %+v and %+v", label, box, top, bottom)
		}
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "1", Step: harness.Step{ID: "step", Tool: "write", Input: toolInput("file_path", filepath.Join(r.a.homeDir, "report.txt"), "content", "Ready")}}}
	})
	frames(r.tt)
	check("It wants to write report.txt", "Needs your OK · 0:00", "Allow once")
	r.a.tasksUI.panelScroll.Y = 0
	frames(r.tt)
	if r.a.tasksUI.panelScroll.Y != 0 {
		t.Error("cannot scroll back to the original request")
	}
	// A second request can arrive without any intervening change of status.
	r.change(item, func(s *harness.Snapshot) {
		s.Asks = []harness.Ask{{ID: "2", Step: harness.Step{ID: "next", Tool: "write", Input: toolInput("file_path", filepath.Join(r.a.homeDir, "notes.txt"), "content", "Next")}}}
	})
	frames(r.tt)
	check("It wants to write notes.txt", "Needs your OK · 0:00", "Allow once")
	answer(r.a, item, "Report saved.")
	frames(r.tt)
	frames(r.tt)
	check("Report saved.", "Result ready", "Record")
	check("Copy", "Result ready", "Record")
}
