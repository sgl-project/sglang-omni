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
