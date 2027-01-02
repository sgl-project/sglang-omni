package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

func TestVocodeBridge(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	var notice string
	a.bar.vocode.notify = func(s string) { notice = s }
	a.tasksUI.draft = "unsent"
	req := sglive.VocodeRequest{Tool: "delegate_to_vocode", Text: "write report", Number: 1}
	a.prefs.Features.TaskTold = false
	a.handleVocode(req)
	if len(*r.runs) != 0 || notice == "" {
		t.Fatal("first use bypassed")
	}
	a.prefs.Features.TaskTold = true
	req.Number = 2
	var starting string
	a.bar.vocode.notify = func(s string) {
		notice = s
		if a.bar.vocode.starting != nil {
			starting = s
		}
	}
	a.handleVocode(req)
	a.handleVocode(req)
	if !strings.Contains(starting, "#2") {
		t.Fatalf("missing acknowledgement before startup completed: %q", starting)
	}
	if len(*r.runs) != 1 || len(a.tasks.items) != 1 {
		t.Fatalf("runs %d, notice %s problem %+v", len(*r.runs), notice, a.tasks.problem)
	}
	item := a.tasks.items[0]
	run := item.run.(*fakeTask)
	if !item.background || a.tasksUI.draft != "unsent" || !slices.Equal(run.said, []fakeWords{{"write report", ""}}) || !strings.Contains(notice, "#2") {
		t.Fatalf("draft %s said %+v notice %s", a.tasksUI.draft, run.said, notice)
	}
	req.Number = 3
	a.handleVocode(req)
	cancel := sglive.VocodeRequest{Tool: "cancel_task"}
	a.handleVocode(cancel)
	if slices.Contains(run.did, "stop") || slices.Contains((*r.runs)[1].did, "stop") {
		t.Fatal("ambiguous cancel")
	}
	cancel.Number = 2
	a.handleVocode(cancel)
	if !slices.Contains(run.did, "stop") || slices.Contains((*r.runs)[1].did, "stop") {
		t.Fatal("wrong cancel")
	}
	a.bar.start++
	cancel.Number = 3
	a.handleVocode(cancel)
	if slices.Contains((*r.runs)[1].did, "stop") {
		t.Fatal("stale cancel")
	}
}

func TestVocodeResult(t *testing.T) {
	a := newPanelRig(t).a
	a.prefs.Privacy.KeepHistory = true
	var notice string
	a.bar.vocode.notify = func(s string) { notice = s }
	a.handleVocode(sglive.VocodeRequest{Tool: "delegate_to_vocode", Text: "write report", Number: 1})
	item := a.tasks.items[0]
	if err := os.WriteFile(filepath.Join(item.dir, "report.pdf"), []byte("sample"), 0600); err != nil {
		t.Fatal(err)
	}
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Waiting; s.Result = "not-a-path" })
	if !strings.HasSuffix(notice, "/report.pdf") {
		t.Fatal("scan did not notify", notice)
	}
	item.files = []foldersnap.Change{{Path: "../wrong"}, {Path: "gone", Kind: "deleted"}, {Path: "report.pdf"}}
	status := sglive.VocodeRequest{Tool: "get_task_status"}
	notice = ""
	a.handleVocode(status)
	if !strings.HasSuffix(notice, "/report.pdf") {
		t.Fatal(notice)
	}
	a.prefs.Privacy.KeepHistory = false
	a.handleVocode(status)
	if strings.Contains(notice, "report.pdf") || strings.Contains(notice, "not-a-path") {
		t.Fatal(notice)
	}
}

func TestVocodeCancelNotice(t *testing.T) {
	a := newPanelRig(t).a
	var notices []string
	a.bar.vocode.notify = func(s string) { notices = append(notices, s) }
	a.handleVocode(sglive.VocodeRequest{Tool: "delegate_to_vocode", Text: "test", Number: 1})
	item := a.tasks.items[0]
	notices = nil
	a.handleVocode(sglive.VocodeRequest{Tool: "cancel_task", Number: 1})
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopping })
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopped })
	if len(notices) != 2 || notices[0] == notices[1] {
		t.Fatalf("want one stopping and one stopped notice, got %v", notices)
	}
	a.handleVocode(sglive.VocodeRequest{Tool: "get_task_status", Number: 1})
	if len(notices) != 3 || notices[2] != notices[1] {
		t.Fatalf("missing explicit status reply: %v", notices)
	}
}
