package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap/snaptest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// The archive is valid for this turn. That alone cannot attribute another
// task's or the user's new file to the current card.
func TestTasksUndoOwnership(t *testing.T) {
	for _, kind := range []string{"same", "alias", "nested", "independent", "read only", "no tool", "failed edit", "shell", "late scan", "write and manual", "wrong path", "unfinished write"} {
		t.Run(kind, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			must := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			dir := t.TempDir()
			a.prefs.Features.TaskDir = dir
			item := send(t, a, tt, "First turn")
			info, err := os.Stat(dir)
			must(err)
			path := filepath.Join(t.TempDir(), "turn.zip")
			f, err := os.Create(path)
			must(err)
			must(zip.NewWriter(f).Close())
			must(f.Close())
			raw, err := os.ReadFile(path)
			must(err)
			change(a, item, func(s *harness.Snapshot) {
				s.Backup = &foldersnap.Archive{Folder: info, Path: path, SHA256: sha256.Sum256(raw)}
				step := harness.Step{Tool: "bash", Done: true}
				if kind == "read only" {
					step.Tool = "read"
				}
				if kind == "failed edit" {
					step.Tool = "edit"
					step.Failed = true
				}
				if kind == "write and manual" || kind == "wrong path" || kind == "unfinished write" {
					name := "mine.txt"
					if kind == "wrong path" {
						name = "another.txt"
					}
					input, err := json.Marshal(map[string]string{"file_path": filepath.Join(dir, name)})
					must(err)
					step.Tool, step.Input, step.Done = "write", string(input), kind != "unfinished write"
				}
				if kind != "no tool" {
					s.Steps = []harness.Step{step}
				}
			})
			switch kind {
			case "same", "nested", "alias", "independent":
				switch kind {
				case "nested":
					a.prefs.Features.TaskDir = filepath.Join(dir, "child")
					must(os.Mkdir(a.tasksDir(), 0700))
				case "alias":
					a.prefs.Features.TaskDir = filepath.Join(t.TempDir(), "alias")
					must(snaptest.LinkDir(dir, a.tasksDir()))
				case "independent":
					a.prefs.Features.TaskDir = t.TempDir()
				}
				other := send(t, a, tt, "Second turn")
				folderOf(t, a, map[string]string{"other.txt": "second"})
				if kind == "independent" {
					must(os.WriteFile(filepath.Join(dir, "mine.txt"), []byte("first"), 0600))
				}
				answer(a, other, "Second reply.")
				answer(a, item, "First reply.")
			case "late scan":
				folderOf(t, a, map[string]string{"mine.txt": "first"})
				var late []func()
				a.postQueue = func(f func()) { late = append(late, f) }
				answer(a, item, "First reply.")
				a.postQueue = nil
				other := send(t, a, tt, "Second turn")
				folderOf(t, a, map[string]string{"other.txt": "second"})
				answer(a, other, "Second reply.")
				if len(late) == 0 {
					t.Fatal("scan not held")
				}
				for _, f := range late {
					f()
				}
			default:
				if kind == "write and manual" {
					folderOf(t, a, map[string]string{"user.txt": "manual"})
				}
				folderOf(t, a, map[string]string{"mine.txt": "new"})
				answer(a, item, "First reply.")
			}
			frames(tt)
			want := kind == "independent" || kind == "shell" || kind == "write and manual"
			t.Logf("files=%q undo=%d noDiff=%t", filesOf(item), len(item.undo.files), item.noDiff)
			if (len(item.undo.files) != 0) != want || item.noDiff {
				t.Fatal("incorrect undo attribution")
			}
			if want && (len(item.undo.files) != 1 || item.undo.files[0].target.Path != "mine.txt") {
				t.Fatal("wrong restore target")
			}
			if kind == "shell" {
				other := send(t, a, tt, "Check the same folder")
				finish := holdTaskPosts(a)
				answer(a, other, "Checked.")
				if !other.atRest() || other.before == nil {
					t.Fatal("expected a final folder scan in progress")
				}
				choice := item.undo.files[0]
				a.undoTaskFile(item.id, choice)
				finish()
				path := filepath.Join(dir, "mine.txt")
				if _, err := os.Stat(path); err != nil || item.undo.message == "" || len(item.undo.files) != 1 {
					t.Fatal("undo ran during the other task's final scan")
				}
				a.undoTaskFile(item.id, choice)
				if _, err := os.Stat(path); !os.IsNotExist(err) || len(item.undo.files) != 0 {
					t.Fatal("undo did not resume after the scan")
				}
			}
		})
	}
}
