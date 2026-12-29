package foldersnap

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// Changes after the confirmation card was drawn must not be overwritten.
// Include same-size manual edits and a hardlink added after fingerprinting.
func TestUndoAfterConfirmation(t *testing.T) {
	for _, kind := range []string{"unchanged", "hardlink before", "hardlink after", "same size edit", "folder replaced", "backup changed"} {
		t.Run(kind, func(t *testing.T) {
			parent := t.TempDir()
			dir := filepath.Join(parent, "work")
			must(t, os.Mkdir(dir, 0700))
			old := filepath.Join(dir, "plan.md")
			must(t, os.WriteFile(old, []byte("old"), 0600))
			before := look(t, dir)
			d, err := os.Open(dir)
			must(t, err)
			info, err := d.Stat()
			must(t, err)
			must(t, d.Close())
			snapshot := &bytes.Buffer{}
			z := zip.NewWriter(snapshot)
			w, err := z.Create("plan.md")
			must(t, err)
			_, err = w.Write([]byte("old"))
			must(t, err)
			must(t, z.Close())
			a := &Archive{Path: filepath.Join(parent, "backup.zip"), SHA256: sha256.Sum256(snapshot.Bytes()), Folder: info}
			must(t, os.WriteFile(a.Path, snapshot.Bytes(), 0600))
			must(t, os.WriteFile(old, []byte("edited"), 0600))
			link := filepath.Join(parent, "alias.md")
			if kind == "hardlink before" {
				must(t, os.Link(old, link))
			}
			files := UndoFiles(dir, a, before, look(t, dir))
			if kind == "hardlink before" {
				if len(files) != 0 {
					t.Fatal("offered to replace a hard link")
				}
				return
			}
			if len(files) != 1 {
				t.Fatalf("expected one file, got %+v", files)
			}
			want := "edited"
			switch kind {
			case "hardlink after":
				must(t, os.Link(old, link))
			case "same size edit":
				want = "manual"
				must(t, os.WriteFile(old, []byte(want), 0600))
			case "folder replaced":
				must(t, os.Rename(dir, filepath.Join(parent, "former")))
				must(t, os.Mkdir(dir, 0700))
				must(t, os.WriteFile(old, []byte(want), 0600))
			case "backup changed":
				must(t, os.WriteFile(a.Path, []byte("corrupt"), 0600))
			}
			saved, err := files[0].Apply(dir)
			if kind == "unchanged" {
				must(t, err)
				b, err := os.ReadFile(filepath.Join(dir, saved))
				must(t, err)
				if string(b) != "edited" {
					t.Fatal("displaced file was not retained")
				}
				want = "old"
			} else if !errors.Is(err, ErrChanged) || saved != "" {
				t.Fatalf("wanted refusal, saved %q: %v", saved, err)
			}
			b, err := os.ReadFile(old)
			must(t, err)
			if string(b) != want {
				t.Errorf("after undo %q, want %q", b, want)
			}
		})
	}
}
