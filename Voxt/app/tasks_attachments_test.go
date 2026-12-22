package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestTaskDropFilesWithSelection(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	path := filepath.Join(t.TempDir(), "report.csv")
	if err := os.WriteFile(path, []byte("sales,125"), 0600); err != nil {
		t.Fatal(err)
	}
	a.attachTaskFiles("", []string{path})
	a.taskSpoken("reply", "Please check sales", proto.App{Name: "Mail"}, "field", "")
	frames(tt)
	if !has(tt, "Send extracted text only: report.csv") || len(*runs) != 0 {
		t.Fatalf("preview: %v", tt.Texts())
	}
	send(t, a, tt, a.tasksUI.draft)
	got := (*runs)[0].said[0]
	if got.words != "reply" || !strings.Contains(got.context, "Please check sales") || !strings.Contains(got.context, "sales,125") || strings.Contains(got.context, filepath.Dir(path)) || a.tasks.selection.files != nil {
		t.Fatalf("unexpected send: %+v", got)
	}
}

func TestTaskDropRemovalAndInvalidFiles(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.tasksUI.draft = "summarize"
	a.attachTaskFiles("", []string{t.TempDir()})
	a.sendTask()
	if !a.tasks.selection.files.blocked() || len(*runs) != 0 {
		t.Fatal("invalid file did not block send")
	}
	frames(tt)
	click(t, tt, "Remove files")
	path := filepath.Join(t.TempDir(), "pending.txt")
	if err := os.WriteFile(path, []byte("removed text"), 0600); err != nil {
		t.Fatal(err)
	}
	finishRead := holdTaskPosts(a)
	a.attachTaskFiles("", []string{path})
	a.sendTask()
	if len(*runs) != 0 {
		t.Fatal("pending file did not block send")
	}
	a.removeTaskFiles()
	finishRead()
	send(t, a, tt, "summarize")
	if (*runs)[0].said[0].context != "" {
		t.Fatal("removed file leaked")
	}
}

func TestTaskFileLimits(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "long.md")
	if err := os.WriteFile(p, []byte(strings.Repeat("字", 32001)), 0600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link.txt")
	if err := os.Symlink(p, link); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{p, link, dir} {
		if s, problem := readTaskFiles([]string{path}); s != "" || problem == "" {
			t.Fatal("unexpected content", path)
		}
	}
}

func TestTaskAttachmentStaysWithDraft(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	first := send(t, a, tt, "first")
	answer(a, first, devExamples()["todos"])
	second := send(t, a, tt, "second")
	answer(a, second, "done")
	a.talkToTask(first.id)
	path := filepath.Join(t.TempDir(), "notes.txt")
	if err := os.WriteFile(path, []byte("private text"), 0600); err != nil {
		t.Fatal(err)
	}
	finishRead := holdTaskPosts(a)
	a.attachTaskFiles(first.id, []string{path})
	a.talkToTask(second.id)
	finishRead()
	if a.tasks.to != second.id || a.tasks.selection.files != nil {
		t.Fatal("file moved to another draft")
	}
	// Continuing checklist items must not prefill a restored file-only draft.
	a.prepareDeveloperFollowUp(first.id, "next item")
	if a.tasks.to != first.id || a.tasksUI.draft != "" {
		t.Fatal("checklist instructions were paired with a parked attachment")
	}
	if !strings.Contains(taskContext(a.tasks.selection), "private text") {
		t.Fatal("file lost on return")
	}
	a.collapseTaskDraft()
	// Reopen through the task list rather than the follow-up action.
	a.panelShowTask(first.id)
	if !a.panel.draft || a.tasks.to != first.id || !strings.Contains(taskContext(a.tasks.selection), "private text") {
		t.Fatal("restored files must reopen the original task editor before typing")
	}
	a.panelShowTask(second.id)
	if a.panel.current != second.id || a.tasks.selection.files != nil || first.waitingDraft == nil {
		t.Fatal("restored files blocked switching or followed the next task")
	}
	a.panelShowTask(first.id)
	if a.tasks.to != first.id || !strings.Contains(taskContext(a.tasks.selection), "private text") {
		t.Fatal("file lost on second return")
	}
}
