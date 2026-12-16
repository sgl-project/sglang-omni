package main

import (
	"archive/zip"
	"crypto/sha256"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestCardChain(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	dir := folderOf(t, a, map[string]string{"a.txt": "v0"})
	file := filepath.Join(dir, "a.txt")
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	read := func(path string) string { t.Helper(); b, err := os.ReadFile(path); must(err); return string(b) }
	var cards []*taskItem
	values := []string{"v0", "V1", "V2", "V3", "V4"}
	makeCard := func(i int) *taskItem {
		item := send(t, a, tt, "Set a.txt to "+values[i])
		path := filepath.Join(t.TempDir(), "turn.zip")
		f, err := os.Create(path)
		must(err)
		z := zip.NewWriter(f)
		fi, err := os.Stat(file)
		must(err)
		h, err := zip.FileInfoHeader(fi)
		must(err)
		dst, err := z.CreateHeader(h)
		must(err)
		_, err = dst.Write([]byte(read(file)))
		must(err)
		must(z.Close())
		must(f.Close())
		info, err := os.Stat(dir)
		must(err)
		change(a, item, func(s *harness.Snapshot) {
			s.Backup = &foldersnap.Archive{Folder: info, Path: path, SHA256: sha256.Sum256([]byte(read(path)))}
			s.Steps = []harness.Step{{Tool: "edit", Detail: "a.txt", Input: `{"file_path":"a.txt"}`, Done: true}}
		})
		folderOf(t, a, map[string]string{"a.txt": values[i]})
		stamp := time.Unix(1700000000+int64(i), 0)
		must(os.Chtimes(file, stamp, stamp))
		answer(a, item, "Updated.")
		frames(tt)
		if len(item.undo.files) != 1 {
			t.Fatal("missing undo")
		}
		a.openTaskRow(item.id, false)
		frames(tt)
		return item
	}
	confirm := func(item *taskItem) {
		a.openTaskRow(item.id, true)
		frames(tt)
		before := read(file)
		click(t, tt, "Undo file changes…")
		click(t, tt, "Changed · \"a.txt\"")
		if read(file) != before || !hasExact(tt, "Cancel") {
			t.Fatal("missing confirmation")
		}
		click(t, tt, "Undo")
		frames(tt)
		if has(tt, "Undo file changes…") {
			t.Fatal("spent operation is still available")
		}
	}
	for i := 1; i <= 3; i++ {
		cards = append(cards, makeCard(i))
	}
	for i := 3; i >= 1; i-- {
		item := cards[i-1]
		confirm(item)
		if item.undo.saved == "" {
			t.Fatalf("missing displaced file on %s: %s", values[i], item.undo.message)
		}
		displaced := read(filepath.Join(dir, item.undo.saved))
		t.Logf("card=%s confirmed=true disk=%s trash=%s", values[i], read(file), displaced)
		if read(file) != values[i-1] || displaced != values[i] {
			t.Fatal("wrong bytes")
		}
		a.openTaskRow(item.id, false)
		frames(tt)
	}
	item := makeCard(4)
	folderOf(t, a, map[string]string{"a.txt": "mine"})
	confirm(item)
	trash, err := filepath.Glob(filepath.Join(dir, ".trash", "undo-*", "a.txt"))
	must(err)
	refusal := hasExact(tt, "The file or backup changed. Voxt could not undo this change.")
	t.Logf("manual edit disk=%s refusal=%t undoVisible=%t trashCount=%d", read(file), refusal, has(tt, "Undo file changes…"), len(trash))
	if read(file) != "mine" || !refusal || len(trash) != 3 {
		t.Fatal("manual change not protected")
	}
}
