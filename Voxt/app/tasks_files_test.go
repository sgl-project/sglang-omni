package main

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// folderOf writes files (name to text) into the tasks folder of a.
func folderOf(t *testing.T, a *app, files map[string]string) string {
	t.Helper()
	dir := a.tasksDir()
	for name, text := range files {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// filesOf is what item's turn changed, in short.
func filesOf(item *taskItem) string {
	var files []string
	for _, f := range item.files {
		files = append(files, f.Kind+" "+f.Path)
	}
	return strings.Join(files, ", ")
}

// TestTasksFiles: a card lists what its last turn changed in the folder,
// and not what another task or the user did there between two turns; a
// click shows the file where it is now.
func TestTasksFiles(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	var shown []string
	was := revealInFinder
	revealInFinder = func(path string) { shown = append(shown, path) }
	t.Cleanup(func() { revealInFinder = was })
	dir := folderOf(t, a, map[string]string{"edit.txt": "before", "old-name.txt": "name"})
	item := send(t, a, tt, "tidy up")
	folderOf(t, a, map[string]string{"edit.txt": "after"})
	if err := os.Rename(filepath.Join(dir, "old-name.txt"), filepath.Join(dir, "new-name.txt")); err != nil {
		t.Fatal(err)
	}
	answer(a, item, "Tidied.")
	frames(tt)
	if got := filesOf(item); got != "changed edit.txt, moved old-name.txt" || !has(tt, "2 files changed") {
		t.Errorf("the files: %s; %q", got, tt.Texts())
	}
	click(t, tt, "old-name.txt")
	a.showTaskFile(item.id, "../elsewhere.txt") // not in its folder: nothing
	if !slices.Equal(shown, []string{filepath.Join(dir, "new-name.txt")}) {
		t.Errorf("shown in Finder: %q", shown)
	}

	folderOf(t, a, map[string]string{"mine.txt": "mine"})
	a.talkToTask(item.id)
	send(t, a, tt, "and a list")
	folderOf(t, a, map[string]string{"list.txt": "list"})
	answer(a, item, "Made.")
	if got := filesOf(item); got != "new list.txt" {
		t.Errorf("the next turn's files: %s", got)
	}
}

// TestTasksLeftRunning: stop only the chosen service, then keep talking.
func TestTasksLeftRunning(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "serve two pages")
	run := (*runs)[0]
	first := harness.Service{Name: "node", PID: 4101}
	run.services = []harness.Service{first, {Name: "node", PID: 4102}}
	answer(a, item, "Both pages are up.")
	if !hasExact(tt, "node") || !hasExact(tt, "PID 4101") || !hasExact(tt, "PID 4102") {
		t.Fatalf("services not shown: %q", tt.Texts())
	}
	click(t, tt, "Stop process 4102")
	if !slices.Equal(run.services, []harness.Service{first}) || !hasExact(tt, "PID 4101") || has(tt, "4102") {
		t.Errorf("after Stop: %q, %q", run.did, tt.Texts())
	}
	a.talkToTask(item.id)
	send(t, a, tt, "check the first page")
	if len(*runs) != 1 || len(run.said) != 2 || slices.Contains(run.did, "close") || has(tt, "PID 4101") {
		t.Errorf("the next words: %d runs, %+v, %q", len(*runs), run.said, run.did)
	}
}

func TestTaskServiceStopFailure(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "serve a page")
	run := (*runs)[0]
	run.services = []harness.Service{{Name: "python", PID: 4201}}
	run.stopErr = errors.New("private details")
	answer(a, item, "Serving.")
	click(t, tt, "Stop process 4201")
	if !has(tt, "Could not confirm that process 4201 stopped.") || !hasExact(tt, "PID 4201") || has(tt, "private details") {
		t.Fatalf("failed stop: %q", tt.Texts())
	}
	run.stopErr, run.listErr = nil, errors.New("private details")
	click(t, tt, "Stop process 4201")
	if !a.tasksBusy() || !has(tt, "Could not check background services.") || has(tt, "private details") {
		t.Fatalf("failed refresh: %q", tt.Texts())
	}
	run.listErr = nil
	click(t, tt, "Retry")
	if a.tasksBusy() || has(tt, "4201") || has(tt, "Could not check") || slices.Contains(run.did, "close") {
		t.Errorf("after refresh: %q, %q", run.did, tt.Texts())
	}
}

func TestTaskServiceStopDoesNotChangeTheNextTurn(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "serve a page")
	run := (*runs)[0]
	run.services = []harness.Service{{Name: "node", PID: 4301}}
	answer(a, item, "Serving.")
	var late []func()
	a.postQueue = func(fn func()) { late = append(late, fn) }
	click(t, tt, "Stop process 4301")
	click(t, tt, "Stop process 4301") // still waiting for confirmation
	if !slices.Equal(run.did, []string{"stop service 4301"}) {
		t.Fatalf("repeated stop: %q", run.did)
	}
	a.postQueue = nil
	a.talkToTask(item.id)
	send(t, a, tt, "another page")
	run.services = []harness.Service{{Name: "python", PID: 4302}}
	answer(a, item, "Serving another page.")
	for _, fn := range late {
		fn()
	}
	if len(late) == 0 || !hasExact(tt, "PID 4302") || has(tt, "4301") {
		t.Errorf("late stop changed the next turn: %q", tt.Texts())
	}
}
