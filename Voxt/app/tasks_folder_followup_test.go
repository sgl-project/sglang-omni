package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestTaskDraftAfterDirectorySwitch(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	old := folderOf(t, a, map[string]string{"a.txt": "V2"})
	item := send(t, a, tt, "Read a.txt")
	answer(a, item, "V2")
	next := t.TempDir()
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = next })
	a.talkToTask(item.id)
	frames(tt)
	oldShown := has(tt, "Task folder: "+homeShort(old, a.homeDir))
	currentShown := has(tt, "New tasks: "+homeShort(next, a.homeDir))
	follow := send(t, a, tt, "Update a.txt")
	t.Logf("old path visible=%t default visible=%t actual follow-up in old=%t", oldShown, currentShown, follow.run.(*fakeTask).cfg.Dir == old)
	if follow != item || follow.run.(*fakeTask).cfg.Dir != old {
		t.Fatal("lost the existing session's directory")
	}
	if !oldShown || !currentShown {
		t.Error("the draft omits the actual working folder")
	}
	answer(a, item, "OK")
	fresh := send(t, a, tt, "New task")
	if fresh == item || fresh.run.(*fakeTask).cfg.Dir != next {
		t.Error("a new task did not use the new default")
	}
}

func TestTaskFolderGoneOnFollowUp(t *testing.T) {
	for _, tc := range []string{"resume", "live", "new", "default"} {
		t.Run(tc, func(t *testing.T) {
			a, tt, runs := newTasksApp(t)
			old, chosen := filepath.Join(a.homeDir, "Old"), filepath.Join(a.homeDir, "New")
			if tc == "default" {
				old = a.ownTasksDir()
			}
			for _, dir := range []string{old, chosen} {
				if err := os.MkdirAll(dir, 0700); err != nil {
					t.Fatal(err)
				}
			}
			a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = old })
			item := send(t, a, tt, "Read a.txt")
			answer(a, item, "V2")
			if tc != "live" {
				a.leaveTaskRun(item)
			}
			if err := os.Rename(old, old+"-away"); err != nil {
				t.Fatal(err)
			}
			a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = chosen })
			a.talkToTask(item.id)
			a.tasksUI.draft = "Edit it"
			a.tasks.selection = taskSelection{Text: "context"}
			a.sendTask()
			frames(tt)
			if a.tasks.problem == nil || a.tasks.problem.Action != "" || hasExact(tt, "Choose a folder…") ||
				!has(tt, "Restore the folder at "+homeShort(old, a.homeDir)) || !has(tt, "To use the default folder") {
				t.Fatalf("missing recovery guidance %+v", a.tasks.problem)
			}
			if _, err := os.Stat(old); !os.IsNotExist(err) {
				t.Fatal("recreated a missing task folder")
			}
			if a.tasks.to != item.id || item.dir != old || a.tasksDir() != chosen || a.tasksUI.draft != "Edit it" || a.tasks.selection.Text != "context" || len(*runs) != 1 || len((*runs)[0].said) != 1 {
				t.Fatal("changed destination, sent or lost the draft")
			}
			if tc == "new" {
				click(t, tt, "Make it a new task")
				frames(tt)
				if a.tasks.to != "" || a.tasks.problem != nil || a.tasksUI.draft != "Edit it" || len(*runs) != 1 || a.tasksPageModel(a.now()).Folder != "" {
					t.Fatal("switching failed or sent before confirmation")
				}
			} else if err := os.Rename(old+"-away", old); err != nil {
				t.Fatal(err)
			}
			frames(tt)
			if len(*runs) != 1 || len((*runs)[0].said) != 1 {
				t.Fatal("sent without confirmation")
			}
			click(t, tt, "Send")
			frames(tt)
			wantDir, wantRuns, wantWords := old, 2, 1
			if tc == "live" {
				wantRuns, wantWords = 1, 2
			}
			if tc == "new" {
				wantDir = chosen
			}
			run := (*runs)[len(*runs)-1]
			if a.tasks.problem != nil || len(*runs) != wantRuns || run.cfg.Dir != wantDir || item.dir != old || len(run.said) != wantWords || run.said[len(run.said)-1].words != "Edit it" || !strings.Contains(run.said[len(run.said)-1].context, "context") {
				t.Fatalf("wrong retry destination or words: %q %+v", run.cfg.Dir, run.said)
			}
		})
	}
}

func TestTaskPanelFolderAfterDirectorySwitch(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	longDir := filepath.Join(a.homeDir, strings.Repeat("project-", 16))
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = longDir })
	old := folderOf(t, a, map[string]string{"a.txt": "V2"})
	item := r.begin("Read a.txt")
	click(t, r.tt, r.view().Capsule.Text)
	answer(a, item, "V2")
	frames(r.tt)
	if r.has("Task folder:") {
		t.Error("no need to repeat the default folder")
	}
	next := t.TempDir()
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = next })
	frames(r.tt)
	want := "Task folder: " + homeShort(old, a.homeDir)
	if path, ok := r.tt.Find(want); !ok || path.H <= 0 || path.H > 24 || path.W > panelCardW {
		t.Errorf("expected a single line for the original folder, got %+v", path)
	}
	r.speak("Update a.txt")
	if !r.has(want) {
		t.Error("the spoken follow-up hides its non-default folder")
	}
	r.key(0, ui.KeyEnter)
	if len(*r.runs) != 1 || len((*r.runs)[0].said) != 2 || item.run.(*fakeTask).cfg.Dir != old {
		t.Fatal("follow-up did not reach the original folder exactly once")
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = old })
	frames(r.tt)
	if r.has("Task folder:") {
		t.Error("the folder hint stayed after restoring the original default")
	}
}
