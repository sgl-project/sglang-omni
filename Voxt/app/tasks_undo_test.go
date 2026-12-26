package main

import (
	"archive/zip"
	"crypto/sha256"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTasksUndoConfirmation(t *testing.T) {
	r := newPanelRig(t)
	a, tt := r.a, r.tt
	dir := folderOf(t, a, map[string]string{"a.txt": "old"})
	item := r.begin("edit a.txt")
	click(t, r.tt, r.view().Capsule.Text)
	path := filepath.Join(t.TempDir(), "turn.zip")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(f)
	dst, err := z.Create("a.txt")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = dst.Write([]byte("old")); err != nil {
		t.Fatal(err)
	}
	if err = z.Close(); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	change(a, item, func(s *harness.Snapshot) {
		s.HasVersions = true
		s.Steps = []harness.Step{{Tool: "bash", Done: true}}
		s.Backup = &foldersnap.Archive{Folder: info, Path: path, SHA256: sha256.Sum256(b)}
	})
	folderOf(t, a, map[string]string{"a.txt": "edited", "unrelated": "mine"})
	answer(a, item, "Done.")
	frames(tt)
	if !r.has("Show previous versions") || !r.has("Send") {
		t.Fatalf("missing versions or follow-up controls: %q", tt.Texts())
	}
	check := func(name, want string) {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || string(data) != want {
			t.Fatalf("%s: %q, %v", name, data, err)
		}
	}
	// The file report can push the undo link under the pinned editor.
	tt.Scroll(150, 215, 0, 5000)
	frames(tt)
	click(t, tt, "Undo file changes…")
	click(t, tt, "Changed · \"a.txt\"")
	click(t, tt, "Cancel")
	check("a.txt", "edited")
	click(t, tt, "Changed · \"a.txt\"")
	click(t, tt, "Undo")
	check("a.txt", "old")
	check("unrelated", "mine")
	check(item.undo.saved, "edited")
	if !has(tt, "Show the file set aside") {
		t.Errorf("missing recovery link: %q", tt.Texts())
	}
	next := item.undo.files[0]
	folderOf(t, a, map[string]string{"unrelated": "mine again"})
	// The file report can push the undo link under the pinned editor.
	tt.Scroll(150, 215, 0, 5000)
	frames(tt)
	click(t, tt, "Undo file changes…")
	// The first undo added a recovery link. Scroll the remaining choice into view.
	tt.Scroll(150, 215, 0, 250)
	frames(tt)
	click(t, tt, "New file · \"unrelated\"")
	click(t, tt, "Undo")
	check("unrelated", "mine again")
	if has(tt, "Undo file changes…") || !has(tt, "The file or backup changed. Voxt could not undo this change.") {
		t.Errorf("refused undo still offered: %q", tt.Texts())
	}
	r.speak("second")
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 || !item.snap.State.Busy() {
		t.Fatal("follow-up did not resume the original task")
	}
	answer(a, item, "Okay.")
	a.undoTaskFile(item.id, next)
	check("unrelated", "mine again")
	if has(tt, "Undo file changes…") {
		t.Error("previous turn's undo still offered")
	}
}
