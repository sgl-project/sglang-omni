package main

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap/snaptest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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

func saveTestVersion(t *testing.T, a *app, item *taskItem) string {
	t.Helper()
	if err := harness.PrepareHome(a.taskHome()); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(a.taskHome(), "Versions", item.snap.ID)
	version := filepath.Join(dir, "first", "report.txt")
	if err := os.MkdirAll(filepath.Dir(version), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(version, []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestTasksFiles: a card lists what its last turn changed in the folder,
// and not what another task or the user did there between two turns; a
// double click opens the file where it is now.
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
	versions := saveTestVersion(t, a, item)
	change(a, item, func(s *harness.Snapshot) { s.HasVersions = true })
	answer(a, item, "Tidied.")
	tt = openListedTask(t, a, tt, item)
	if got := filesOf(item); got != "changed edit.txt, moved old-name.txt" || !has(tt, "2 files changed") {
		t.Errorf("the files: %s; %q", got, tt.Texts())
	}
	click(t, tt, "Show previous versions")
	var opened []string
	oldOpen := openTaskDocument
	openTaskDocument = func(path string) error { opened = append(opened, path); return nil }
	t.Cleanup(func() { openTaskDocument = oldOpen })
	var copied string
	a.copyText = func(text string) error { copied = text; return nil }
	click(t, tt, "old-name.txt")
	if len(shown) != 1 || len(opened) != 0 {
		t.Fatal("single click launched or revealed a file")
	}
	click(t, tt, "old-name.txt")
	openMenu(t, tt, "edit.txt")
	choose(t, tt, "Open")
	if !slices.Equal(opened, []string{filepath.Join(dir, "new-name.txt"), filepath.Join(dir, "edit.txt")}) {
		t.Fatalf("opened %q", opened)
	}
	openMenu(t, tt, "old-name.txt")
	choose(t, tt, "Copy path")
	if copied != filepath.Join(dir, "new-name.txt") {
		t.Fatal(copied)
	}
	openMenu(t, tt, "old-name.txt")
	choose(t, tt, "Copy file name")
	if copied != "new-name.txt" {
		t.Fatal(copied)
	}
	openMenu(t, tt, "old-name.txt")
	choose(t, tt, i18n.Platform("Show in Finder", "Show in File Explorer"))
	a.openTaskFile(item.id, "../elsewhere.txt")
	a.openTaskFile(item.id, "old-name.txt")
	if runtime.GOOS == "windows" {
		// Windows has no executable bit. A file replaced by a directory
		// must be revealed rather than launched at click time.
		if err := os.Rename(filepath.Join(dir, "edit.txt"), filepath.Join(dir, "moved.txt")); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(filepath.Join(dir, "edit.txt"), 0700); err != nil {
			t.Fatal(err)
		}
	} else if err := os.Chmod(filepath.Join(dir, "edit.txt"), 0755); err != nil {
		t.Fatal(err)
	}
	a.openTaskFile(item.id, "edit.txt")
	if len(opened) != 2 {
		t.Fatalf("unexpected launches %v", opened)
	}
	a.showTaskFile(item.id, "../elsewhere.txt") // not in its folder: nothing
	if !slices.Equal(shown, []string{versions, filepath.Join(dir, "new-name.txt"), filepath.Join(dir, "edit.txt")}) {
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
	a.removeTask(item.id)
	a.tasks.forgets.Wait()
	if b, err := os.ReadFile(filepath.Join(versions, "first", "report.txt")); err != nil || string(b) != "original" {
		t.Errorf("deleting the task lost its original: %q, %v", b, err)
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

// A folder diff cannot tell which overlapping turn wrote the file. A
// successful edit step still belongs to the task that ran it.
func TestTasksConcurrentFiles(t *testing.T) {
	for _, kind := range []string{"same", "alias", "nested", "independent"} {
		t.Run(kind, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			dir := folderOf(t, a, map[string]string{"notes.txt": "draft"})
			text := send(t, a, tt, "shorten the selection")
			text.target, text.field = panelNotes, "field"
			switch kind {
			case "alias":
				link := filepath.Join(t.TempDir(), "work")
				if err := snaptest.LinkDir(dir, link); err != nil {
					t.Fatal(err)
				}
				a.prefs.Features.TaskDir = link
			case "nested":
				a.prefs.Features.TaskDir = filepath.Join(dir, "child")
				if err := os.Mkdir(a.tasksDir(), 0700); err != nil {
					t.Fatal(err)
				}
			case "independent":
				a.prefs.Features.TaskDir = t.TempDir()
			}
			writer := send(t, a, tt, "write todo.txt")
			change(a, writer, func(s *harness.Snapshot) { s.Steps = []harness.Step{{Tool: "write", Done: true}} })
			folderOf(t, a, map[string]string{"todo.txt": "from writer"})
			answer(a, writer, "Created.")
			answer(a, text, "Shorter.")
			if len(text.files) > 0 || !a.canInsertTask(text) || !writer.reports() || writer.noDiff {
				t.Fatalf("text files %q insert %t; writer reports %t noDiff %t", filesOf(text), a.canInsertTask(text), writer.reports(), writer.noDiff)
			}
			if (filesOf(writer) == "new todo.txt") != (kind == "independent") {
				t.Fatalf("writer files: %q", filesOf(writer))
			}
			next := send(t, a, tt, "make next.txt")
			folderOf(t, a, map[string]string{"next.txt": "next"})
			answer(a, next, "Done.")
			if filesOf(next) != "new next.txt" {
				t.Fatalf("next files: %q", filesOf(next))
			}
		})
	}
}

func TestTasksDelayedFolderScan(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	first := send(t, a, tt, "shorten")
	var pending []func()
	a.postQueue = func(f func()) { pending = append(pending, f) }
	a.taskFolderChanged(first)
	a.postQueue = nil
	if len(pending) == 0 {
		t.Fatal("no pending scan")
	}
	first.snap.State = harness.Waiting
	second := send(t, a, tt, "make next.txt")
	folderOf(t, a, map[string]string{"next.txt": "next"})
	answer(a, second, "Created.")
	for _, fn := range pending {
		fn()
	}
	if len(first.files) != 0 || first.noDiff || filesOf(second) != "new next.txt" {
		t.Fatalf("old %q new %q", filesOf(first), filesOf(second))
	}
}

func TestTaskFolderIdentityChanged(t *testing.T) {
	for _, kind := range []string{"directory replaced", "alias retargeted", "empty replacement"} {
		t.Run(kind, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			must := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			root := t.TempDir()
			selected := filepath.Join(root, "selected")
			if kind == "alias retargeted" {
				must(snaptest.LinkDir(t.TempDir(), selected))
			} else {
				must(os.Mkdir(selected, 0700))
			}
			a.prefs.Features.TaskDir = selected
			if kind != "empty replacement" {
				folderOf(t, a, map[string]string{"a.txt": "V2"})
			}
			item := send(t, a, tt, "Read this folder")
			change(a, item, func(s *harness.Snapshot) { s.Steps = []harness.Step{{Tool: "read", Done: true}} })
			must(os.Rename(selected, filepath.Join(root, "old")))
			if kind == "alias retargeted" {
				must(snaptest.LinkDir(t.TempDir(), selected))
			} else {
				must(os.Mkdir(selected, 0700))
			}
			if kind != "empty replacement" {
				folderOf(t, a, map[string]string{"different.txt": "V4"})
			}
			answer(a, item, "Read.")
			frames(tt)
			if len(item.files) != 0 || item.noDiff || hasExact(tt, noDiffNote) || item.reports() {
				t.Fatalf("wrong observation after folder replacement: files=%q noDiff=%t", filesOf(item), item.noDiff)
			}
		})
	}
}

func TestTaskFolderAliasChanges(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	dir := t.TempDir()
	link := filepath.Join(t.TempDir(), "work")
	if err := snaptest.LinkDir(dir, link); err != nil {
		t.Fatal(err)
	}
	a.prefs.Features.TaskDir = link
	task := send(t, a, tt, "save my notes")
	folderOf(t, a, map[string]string{"notes.txt": "written"})
	answer(a, task, "Saved.")
	if got := filesOf(task); got != "new notes.txt" {
		t.Fatalf("alias changes: %q", got)
	}
}

func TestTaskProgramsFinderOnly(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "create programs")
	dir := folderOf(t, a, map[string]string{"binary": "binary", "script": "#!/bin/sh\nexit 0\n", "job.command": "test"})
	for _, name := range []string{"binary", "script"} {
		if err := os.Chmod(filepath.Join(dir, name), 0700); err != nil {
			t.Fatal(err)
		}
	}
	answer(a, item, "Created.")
	tt = openListedTask(t, a, tt, item)
	if has(tt, "Run file") {
		t.Fatal("task program is runnable")
	}
	for _, name := range []string{"binary", "script", "job.command"} {
		if got := openMenu(t, tt, name); !slices.Equal(got, []string{i18n.Platform("Show in Finder", "Show in File Explorer"), "-", "Copy path", "Copy file name"}) {
			t.Errorf("%s menu %q", name, got)
		}
	}
}
