package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskDroppedFolder(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("Summarize the report")
	a.tasks.quick = true
	old := a.tasksDir()
	dir, _ := filepath.EvalSymlinks(t.TempDir())
	file := filepath.Join(dir, "report.csv")
	photo := filepath.Join(dir, "graph.jpg")
	if err := os.WriteFile(file, []byte("one,two"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(photo, boxJPEGOf(t, 20, 20), 0600); err != nil {
		t.Fatal(err)
	}
	a.dropTaskPaths([]string{file, dir, photo, file})
	frames(r.tt)
	if !r.has("Allow Vocode to read and change files in this folder for this task?") {
		t.Error("folder consent must refer to Vocode regardless of the configured model")
	}
	v := r.view().Draft
	if v.Ready || v.Inputs.Pending != dir || len(v.Inputs.Files) != 2 || v.Inputs.Files[1].Thumb == nil || a.draftDir() != old {
		t.Fatalf("drop %+v", v)
	}
	r.key(0, ui.KeyEnter)
	a.sendTask()
	if len(a.tasks.items) != 0 {
		t.Fatal("sent before approval")
	}
	click(t, r.tt, "Don’t allow")
	frames(r.tt)
	if a.draftDir() != old || !r.view().Draft.Ready {
		t.Fatal("refusal changed folder or blocked draft")
	}
	a.dropTaskPaths([]string{dir})
	frames(r.tt)
	click(t, r.tt, "Allow for this task")
	frames(r.tt)
	if a.draftDir() != dir || a.tasksDir() != old {
		t.Fatal("wrong grant")
	}
	a.removeTaskInput(file)
	frames(r.tt)
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 {
		t.Fatalf("not sent: %v", r.tt.Texts())
	}
	item := a.tasks.items[0]
	run := item.run.(*fakeTask)
	if run.cfg.Dir != dir || !strings.Contains(run.said[0].context, photo) || strings.Contains(run.said[0].context, file) || a.draftDir() != old || a.tasks.inputs != nil || a.panel.open {
		t.Fatal("wrong scope, context or panel state")
	}
}
func TestTaskDroppedFolderReplaced(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("inspect")
	a.dropTaskPaths([]string{a.homeDir})
	if a.tasks.inputs.pending.path != "" {
		t.Fatal("whole home")
	}
	dir := t.TempDir()
	a.dropTaskPaths([]string{dir})
	a.resolveDraftFolder(true)
	if err := os.Rename(dir, dir+"-old"); err != nil {
		t.Fatal(err)
	}
	defer os.Remove(dir + "-old")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	a.sendTask()
	if len(a.tasks.items) != 0 || a.tasksUI.draft == "" || a.tasks.problem == nil {
		t.Fatal("used a replaced directory or lost draft")
	}
}

func TestTaskGrantStaysWithDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("prepare the report")
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	before := r.view().Height
	a.dropTaskPaths([]string{dir})
	a.resolveDraftFolder(true)
	frames(r.tt)
	if r.view().Height != before || !r.has("Folder authorized") {
		t.Fatalf("grant needs only a status beside the folder: %q", r.tt.Texts())
	}
	saved := a.currentTaskDraft()
	a.showTaskDraft(waitingTaskDraft{})
	if a.draftDir() == dir {
		t.Fatal("folder carried over to an unrelated draft")
	}
	a.showTaskDraft(saved)
	if a.draftDir() != dir {
		t.Fatal("lost the grant on return")
	}
	a.removeTaskInput(dir)
	if a.draftDir() != a.tasksDir() {
		t.Fatal("removing the folder did not revoke the grant")
	}
}

func TestTaskRewriteKeepsInputs(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("first version")
	a.tasks.quick = true
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(dir, "report.csv")
	if err := os.WriteFile(file, []byte("one,two"), 0600); err != nil {
		t.Fatal(err)
	}
	a.dropTaskPaths([]string{file, dir})
	a.resolveDraftFolder(true)
	a.tasksUI.draft = ""
	a.editTaskDraft("")
	if !r.view().Quick || a.draftDir() != dir || len(r.view().Draft.Inputs.Files) != 1 || a.tasks.selection.Text != "" {
		t.Fatal("clearing the text lost inputs or retained the old selection")
	}
	a.sendTask()
	if len(a.tasks.items) != 0 {
		t.Fatal("sent without instructions")
	}
	a.panelFold()
	a.reopenTaskPanel()
	if !r.view().Quick || !a.panel.draft {
		t.Fatal("could not reopen the file-only draft")
	}
	a.tasksUI.draft = "revised version"
	a.editTaskDraft("")
	a.sendTask()
	if len(a.tasks.items) != 1 {
		t.Fatal("could not send rewritten task")
	}
	run := a.tasks.items[0].run.(*fakeTask)
	if run.cfg.Dir != dir || !strings.Contains(run.said[0].context, file) || strings.Contains(run.said[0].context, "the selected words") {
		t.Fatal("wrong folder or context after rewriting")
	}
}

func TestTaskFolderOnlyDraftIsolated(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first task")
	a.newPanelTask()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	a.dropTaskPaths([]string{dir})
	a.taskHeard(taskSpeech{text: "late reply"}, first.id)
	if first.waitingDraft == nil || a.tasks.to != "" || a.tasksUI.draft != "" {
		t.Fatal("late speech took over a draft awaiting folder confirmation")
	}
	a.panelShowTask(first.id)
	if a.tasks.inputs != nil || a.tasksUI.draft != "late reply" {
		t.Fatal("wrong draft on the original task")
	}
	a.newPanelTask()
	if r.view().Draft.Inputs.Pending != dir {
		t.Fatal("lost the pending folder when switching tasks")
	}
}

func TestTaskLateFolderPicker(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("first request")
	var picked func(string)
	old := chooseFolder
	t.Cleanup(func() { chooseFolder = old })
	chooseFolder = func(_ *app, _, _ string, then func(string)) { picked = then }
	a.pickDraftFolder()
	a.sendTask()
	a.newPanelTask()
	picked(t.TempDir())
	if a.tasks.inputs.blocked() {
		t.Fatal("a late folder choice attached to the next task")
	}
}

func TestTaskInputReplacedDuringSetup(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("read this file")
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(dir, "report.csv")
	if err := os.WriteFile(file, []byte("chosen"), 0600); err != nil {
		t.Fatal(err)
	}
	a.dropTaskPaths([]string{file, dir})
	a.resolveDraftFolder(true)
	if got := a.tasksPageModel(r.clock).Settings; got != "Task folder: "+homeShort(dir, a.homeDir) {
		t.Errorf("page shows the wrong working folder: %q", got)
	}
	find := a.findHarness
	a.findHarness = func() (string, error) {
		if err := os.Rename(file, file+".old"); err != nil {
			return "", err
		}
		if err := os.WriteFile(file, []byte("replacement"), 0600); err != nil {
			return "", err
		}
		return find()
	}
	a.sendTask()
	for _, run := range *r.runs {
		if len(run.said) != 0 {
			t.Fatal("sent the replaced attachment")
		}
	}
	if len(a.tasks.items) != 0 || a.tasks.problem == nil || !strings.Contains(a.tasks.problem.Text, "A dropped item changed") || a.tasksUI.draft != "read this file" {
		t.Fatalf("did not keep the blocked draft: %+v", a.tasks.problem)
	}
	a.findHarness = find
	a.removeTaskInput(file)
	a.sendTask()
	if len(a.tasks.items) != 1 {
		t.Fatal("retry did not start a task")
	}
	run := a.tasks.items[0].run.(*fakeTask)
	if run.cfg.Dir != dir || len(run.said) != 1 || strings.Contains(run.said[0].context, file) {
		t.Fatal("retry lost the grant or included a removed file")
	}
}

func TestTaskDropFocusAfterAppSwitch(t *testing.T) {
	old := frontmostPID
	t.Cleanup(func() { frontmostPID = old })
	for _, moved := range []bool{false, true} {
		r := newPanelRig(t)
		a := r.a
		a.newPanelTask()
		front := os.Getpid() + 1
		frontmostPID = func() int { return front }
		finish := holdTaskPosts(a)
		a.dropTaskPaths([]string{t.TempDir()})
		a.panelFocused(false)
		a.tasksUI.focusDraft = false
		if moved {
			front++
		}
		finish()
		if a.tasks.inputs.pending.path == "" || a.panel.keyed != !moved || a.tasksUI.focusDraft != !moved {
			t.Fatalf("switched=%v, keyed=%v, focus=%v", moved, a.panel.keyed, a.tasksUI.focusDraft)
		}
	}
}

func TestTaskEmptyInputsAllowFollowUp(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first task")
	a.newPanelTask()
	a.dropTaskPaths([]string{t.TempDir()})
	a.resolveDraftFolder(false)
	a.taskHeard(taskSpeech{text: "follow up"}, first.id)
	a.sendTask()
	if said := first.run.(*fakeTask).said; len(said) != 2 || said[1].words != "follow up" {
		t.Fatal("a rejected folder blocked the follow-up")
	}
}

func TestTaskSpeechDuringSendInputs(t *testing.T) {
	for _, newTask := range []bool{false, true} {
		r := newPanelRig(t)
		a := r.a
		r.speak("first request")
		dir, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		file := filepath.Join(dir, "report.csv")
		if err := os.WriteFile(file, []byte("chosen"), 0600); err != nil {
			t.Fatal(err)
		}
		a.dropTaskPaths([]string{dir, file})
		a.resolveDraftFolder(true)
		finish := holdTaskPosts(a)
		a.sendTask()
		r.speak("second request")
		if newTask {
			a.talkToTask("")
		}
		finish()
		if len(a.tasks.items) != 1 || a.tasksUI.draft != "second request" {
			t.Fatal("lost follow-up speech")
		}
		first := a.tasks.items[0].run.(*fakeTask)
		if newTask {
			if a.draftDir() != dir || len(a.taskInputsView().Files) != 1 {
				t.Fatal("the new draft lost its folder or file")
			}
			a.sendTask()
			if len(a.tasks.items) != 2 {
				t.Fatal("new draft did not send")
			}
			second := a.tasks.items[0].run.(*fakeTask)
			if second.cfg.Dir != dir || !strings.Contains(second.said[0].context, file) {
				t.Fatal("new task lost the reviewed inputs")
			}
		} else {
			a.sendTask()
			if len(first.said) != 2 || first.cfg.Dir != dir || strings.Contains(first.said[1].context, file) {
				t.Fatal("the follow-up changed conversations or repeated the attachment")
			}
		}
	}
}
