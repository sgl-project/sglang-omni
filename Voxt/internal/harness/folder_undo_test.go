//go:build !windows

package harness

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// Exercise the same ZIP and snapshot boundaries as Voxt, including an
// initially empty task folder and a move between different directories.
func TestFolderUndo(t *testing.T) {
	for _, kind := range []string{"new", "changed", "deleted", "moved", "after a later undo", "later write", "later file", "hard link", "leaf link", "parent link", "trash link", "wrong archive", "different folder"} {
		t.Run(kind, func(t *testing.T) {
			s := fake(t)
			dir := s.cfg.Dir
			at := filepath.Join(dir, "sub", "notes.txt")
			must := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			check := func(file, want string) {
				t.Helper()
				got, err := os.ReadFile(file)
				if err != nil || string(got) != want {
					t.Fatalf("%s: %q, %v", file, got, err)
				}
			}
			look := func() foldersnap.Folder {
				f, err := foldersnap.Look(dir, 100)
				must(err)
				return f
			}
			if kind != "new" {
				must(os.Mkdir(filepath.Dir(at), 0700))
				must(os.WriteFile(at, []byte("before"), 0600))
			}
			before := look()
			must(s.saveFolder(t.TempDir()))
			archive := s.Snapshot().Backup
			switch kind {
			case "deleted", "later file":
				must(os.Remove(at))
				must(os.Remove(filepath.Dir(at)))
			case "moved":
				must(os.Rename(at, filepath.Join(dir, "z.txt")))
			default:
				must(os.MkdirAll(filepath.Dir(at), 0700))
				must(os.WriteFile(at, []byte("after"), 0600))
			}
			options := foldersnap.UndoFiles(dir, archive, before, look())
			if len(options) == 0 || options[0].Path != "sub/notes.txt" {
				t.Fatalf("wrong choices: %+v", options)
			}
			undo := options[0]
			switch kind {
			case "new", "changed", "deleted", "moved":
				saved, err := undo.Apply(dir)
				must(err)
				if kind == "new" || kind == "changed" {
					check(filepath.Join(dir, saved), "after")
				}
				if kind == "new" {
					if _, err := os.Stat(at); !errors.Is(err, os.ErrNotExist) {
						t.Fatalf("new file still present: %v", err)
					}
				} else {
					check(at, "before")
				}
				if kind == "moved" {
					check(filepath.Join(dir, "z.txt"), "before")
					_, err := options[1].Apply(dir)
					must(err)
					check(at, "before")
				}
				if _, err := undo.Apply(dir); err == nil {
					t.Fatal("replayed old undo")
				}
				return
			case "after a later undo":
				later := look()
				must(s.saveFolder(t.TempDir()))
				must(os.WriteFile(at, []byte("later turn"), 0600))
				_, err := foldersnap.UndoFiles(dir, s.Snapshot().Backup, later, look())[0].Apply(dir)
				must(err)
				check(at, "after")
				_, err = undo.Apply(dir)
				must(err)
				check(at, "before")
				return
			case "later write":
				// Keep the length and modification time. Metadata alone cannot protect this edit.
				info, err := os.Stat(at)
				must(err)
				must(os.WriteFile(at, []byte("later"), 0600))
				must(os.Chtimes(at, info.ModTime(), info.ModTime()))
			case "later file":
				must(os.Mkdir(filepath.Dir(at), 0700))
				must(os.WriteFile(at, []byte("later"), 0600))
			case "hard link":
				must(os.Link(at, filepath.Join(dir, "other")))
			case "leaf link":
				other := filepath.Join(dir, "other")
				must(os.Rename(at, other))
				must(os.Symlink(other, at))
			case "parent link":
				other := filepath.Join(dir, "other")
				must(os.Rename(filepath.Dir(at), other))
				must(os.Symlink("other", filepath.Dir(at)))
			case "trash link":
				must(os.Symlink(t.TempDir(), filepath.Join(dir, ".trash")))
			case "wrong archive":
				must(os.WriteFile(archive.Path, []byte("bad ZIP"), 0600))
			case "different folder":
				dir = t.TempDir()
			}
			if _, err := undo.Apply(dir); err == nil {
				t.Fatal("unsafe restore")
			}
			if kind == "later file" || kind == "later write" {
				check(at, "later")
			} else {
				check(at, "after")
			}
		})
	}
}
