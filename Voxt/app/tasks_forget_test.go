package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// dshKeeps puts conversations in the app's dsh home, each in the folder
// of the place it was had in, and returns those that are there.
func dshKeeps(t *testing.T, a *app, names ...string) func() []string {
	t.Helper()
	sessions := filepath.Join(a.harnessDir(), "home", "sessions")
	for _, name := range names {
		if err := os.MkdirAll(filepath.Join(sessions, name), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(sessions, name, "session.v4.jsonl.zstd"), []byte("words"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return func() []string {
		found, _ := filepath.Glob(filepath.Join(sessions, "*", "*"))
		for i := range found {
			found[i], _ = filepath.Rel(sessions, found[i])
		}
		return found
	}
}

// keptText reports whether the app's database, its log included, has text.
func keptText(t *testing.T, a *app, text string) bool {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join(a.dataDir(), "*"))
	for _, file := range files {
		if data, err := os.ReadFile(file); err == nil && bytes.Contains(data, []byte(text)) {
			return true
		}
	}
	return false
}

// TestTasksAreForgotten: Remove, Clear history and Keep history off delete
// a task at rest, with its and its subagents' conversations in dsh's home,
// and nothing else there. One at work goes on.
func TestTasksAreForgotten(t *testing.T) {
	for name, forget := range map[string]func(*app, string){
		"remove": func(a *app, id string) { a.removeTask(id) },
		"clear":  func(a *app, _ string) { a.clearHistory() },
		"keep history off": func(a *app, _ string) {
			a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
		},
	} {
		t.Run(name, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			left := dshKeeps(t, a, "--work--/s1", "--work--/agent-1", "--work--/s2", "--work--/not-voxts", "--other--/s1x")
			item := send(t, a, tt, "the zebra words")
			change(a, item, func(s *harness.Snapshot) { s.Agents = []string{"agent-1"} })
			answer(a, item, "The zebra answer.")
			busy := send(t, a, tt, "still at work")
			if !keptText(t, a, "zebra words") {
				t.Fatal("the task was not kept")
			}
			forget(a, item.id)
			if len(a.tasks.items) != 1 || a.tasks.items[0] != busy {
				t.Errorf("%d tasks are left", len(a.tasks.items))
			}
			if got := left(); !slices.Equal(got, []string{"--other--/s1x", "--work--/not-voxts", "--work--/s2"}) {
				t.Errorf("conversations left: %q", got)
			}
			if doc, _, _ := a.lib.store.Documents().Get(t.Context(), tasksKey); bytes.Contains(doc, []byte("zebra")) {
				t.Errorf("the document: %s", doc)
			}
			if name == "clear" && keptText(t, a, "zebra") {
				t.Error("the words are still in the database's file")
			}
		})
	}
}

// TestTasksWithoutHistoryGoAtTheQuit: what is done with Keep history off
// is deleted as Voxt quits, also what was still at work.
func TestTasksWithoutHistoryGoAtTheQuit(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	left := dshKeeps(t, a, "--work--/s1", "--work--/s2", "--work--/not-voxts")
	answer(a, send(t, a, tt, "first"), "One.")
	send(t, a, tt, "second")
	a.quit()
	if got := left(); !slices.Equal(got, []string{"--work--/not-voxts"}) {
		t.Errorf("conversations left: %q", got)
	}
}

// TestForgottenAfterARestart: a kept task still knows its conversations,
// and a name that is a path deletes nothing.
func TestForgottenAfterARestart(t *testing.T) {
	dir := t.TempDir()
	a, _, tt := newTestAppIn(t, dir)
	fakeTasks(t, a)
	a.navigate(tasksPath)
	left := dshKeeps(t, a, "--work--/s1", "--work--/agent-1", "--work--/not-voxts")
	item := send(t, a, tt, "first")
	change(a, item, func(s *harness.Snapshot) { s.Agents = []string{"agent-1", "..", ".", "", "../--work--"} })
	answer(a, item, "One.")
	a.quit()
	b, _, _ := newTestAppIn(t, dir)
	b.removeTask(item.id)
	if got := left(); len(b.tasks.items) != 0 || !slices.Equal(got, []string{"--work--/not-voxts"}) {
		t.Errorf("%d tasks, conversations left: %q", len(b.tasks.items), got)
	}
}

func TestTasksClearWhileDisabled(t *testing.T) {
	for _, op := range []string{"clear", "disable-history"} {
		t.Run(op, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			answer(a, send(t, a, tt, "saved"), "ok")
			doc, ok, err := a.lib.store.Documents().Get(t.Context(), tasksKey)
			if !ok || err != nil {
				t.Fatal(err)
			}
			b, _, _ := newTestApp(t)
			left := dshKeeps(t, b, "folder/s1", "folder/other")
			if err = b.lib.store.Documents().Put(t.Context(), tasksKey, doc); err != nil {
				t.Fatal(err)
			}
			b.tasks.loaded = false
			b.findHarness = func() (string, error) { t.Fatal("looked for dsh while disabled"); return "", nil }
			b.openTasks()
			if op == "clear" {
				b.clearHistory()
			} else {
				b.setKeepHistory(false)
			}
			if got := left(); !slices.Equal(got, []string{"folder/other"}) {
				t.Fatalf("remaining: %v", got)
			}
			if len(b.tasks.items) != 0 {
				t.Fatal("task retained")
			}
		})
	}
}

func TestClearBeforeTaskLoad(t *testing.T) {
	for _, op := range []string{"clear", "disable", "disabled-at-start"} {
		t.Run(op, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			if op == "disabled-at-start" {
				a.setKeepHistory(false)
			}
			docs := a.lib.store.Documents()
			if err := docs.Put(t.Context(), tasksKey, []byte(`[{"id":"old","session":"primary","sessions":["child"]}]`)); err != nil {
				t.Fatal(err)
			}
			left := dshKeeps(t, a, "folder/primary", "folder/child", "folder/unrelated")
			a.tasks.loaded = false
			var queue []func()
			a.postQueue = func(f func()) { queue = append(queue, f) }
			a.openTasks()
			a.postQueue = nil
			switch op {
			case "clear":
				a.clearHistory()
			case "disable":
				a.setKeepHistory(false)
				a.setKeepHistory(true)
			}
			for _, f := range queue {
				f()
			}
			if a.task("old") != nil {
				t.Error("delayed read restored a cleared task")
			}
			if got := left(); !slices.Equal(got, []string{"folder/unrelated"}) {
				t.Errorf("remaining sessions: %v", got)
			}
			if data, _, err := docs.Get(t.Context(), tasksKey); err != nil || bytes.Contains(data, []byte("primary")) {
				t.Fatalf("old task on disk: %s, %v", data, err)
			}
		})
	}
}

func TestTaskRetention(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	old := send(t, a, tt, "old")
	answer(a, old, "done")
	left := dshKeeps(t, a, "folder/s1", "folder/other")
	a.talkToTask(old.id)
	files := &taskFiles{names: "pending.pdf"}
	a.tasks.selection.files = files
	for i := range tasksKept {
		a.tasks.items = append([]*taskItem{{id: "new-" + itoa(i)}}, a.tasks.items...)
	}
	a.saveTasks()
	if a.task(old.id) != old || a.tasks.to != old.id || a.tasks.selection.files != files {
		t.Fatal("automatic retention removed a draft while its file was loading")
	}
	a.removeTaskFiles()
	a.tasksUI.draft = "unfinished reply"
	a.tasks.selection.Text = "selected text"
	a.saveTasks()
	if a.task(old.id) != old || a.tasksUI.draft != "unfinished reply" || a.tasks.selection.Text != "selected text" {
		t.Fatal("automatic retention removed a follow-up and its selection")
	}
	a.tasksUI.draft = ""
	a.editTaskDraft(old.id)
	a.saveTasks()
	if a.task(old.id) != nil || !slices.Equal(left(), []string{"folder/other"}) {
		t.Fatal("old task or conversation remained past the limit")
	}
	if len(a.tasksDocument()) != tasksKept {
		t.Fatal("wrong number of saved tasks")
	}
}
