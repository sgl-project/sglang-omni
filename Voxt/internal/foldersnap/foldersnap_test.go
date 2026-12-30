package foldersnap

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

// write makes the files in dir, name by name; a name ending in "/" is a
// folder. Each file's text is its name, and its time its own.
func write(t *testing.T, dir string, names ...string) {
	t.Helper()
	for i, name := range names {
		at := filepath.Join(dir, name)
		if strings.HasSuffix(name, "/") {
			must(t, os.MkdirAll(at, 0o755))
			continue
		}
		must(t, os.MkdirAll(filepath.Dir(at), 0o755))
		must(t, os.WriteFile(at, []byte(name), 0o644))
		when := time.Unix(int64(1000+i), 0)
		must(t, os.Chtimes(at, when, when))
	}
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func look(t *testing.T, dir string) Folder {
	t.Helper()
	folder, err := Look(dir, 1000)
	must(t, err)
	return folder
}

// TestDiff: each thing that happened is told once, as a user would.
func TestDiff(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	write(t, dir, "keep.txt", "edit.txt", "delete.txt", "old-name.txt", "photo.jpg", "trashed.txt",
		"dropped/a.txt", "dropped/b/c.txt", "misc stuff/a.txt", "misc stuff/sub/b.txt", "becomes-folder", "becomes-file/x.txt", "empty/", "sub/mode.txt")
	if err := os.Symlink("keep.txt", at("link")); err != nil && runtime.GOOS == "windows" {
		t.Skip("a symbolic link to a file needs Developer Mode on Windows:", err)
	} else {
		must(t, err)
	}
	then := look(t, dir)
	if got := Diff(then, look(t, dir)); len(got) != 0 {
		t.Fatalf("nothing happened: %+v", got)
	}

	must(t, os.WriteFile(at("edit.txt"), []byte("after, and longer"), 0o644))
	must(t, os.Remove(at("delete.txt")))
	write(t, dir, "made/inside/n.txt", "sub/added.txt", "2024/other.txt", ".trash/", ".DS_Store", "sub/._x")
	for from, to := range map[string]string{"old-name.txt": "new-name.txt", "photo.jpg": "2024/photo.jpg", "trashed.txt": ".trash/trashed.txt", "misc stuff": "misc-stuff"} {
		must(t, os.Rename(at(from), at(to)))
	}
	for _, name := range []string{"dropped", "becomes-folder", "becomes-file", "empty", "link"} {
		must(t, os.RemoveAll(at(name)))
	}
	write(t, dir, "becomes-folder/y.txt", "becomes-file")
	must(t, os.Symlink("edit.txt", at("link")))
	must(t, os.Chmod(at("sub/mode.txt"), 0o600))

	want := []Change{
		{"2024", New, ""}, {"becomes-file", Changed, ""}, {"becomes-folder", Changed, ""}, {"delete.txt", Deleted, ""}, {"dropped", Deleted, ""},
		{"edit.txt", Changed, ""}, {"empty", Deleted, ""}, {"link", Changed, ""}, {"made", New, ""}, {"misc stuff", Moved, "misc-stuff"},
		{"old-name.txt", Moved, "new-name.txt"}, {"photo.jpg", Moved, "2024/photo.jpg"}, {"sub/added.txt", New, ""}, {"sub/mode.txt", Changed, ""}, {"trashed.txt", Deleted, ""},
	}
	if got := Diff(then, look(t, dir)); !slices.Equal(got, want) {
		t.Errorf("got\n%+v\nwant\n%+v", got, want)
	}
}

// TestDiffDoesNotGuess: of two new files that could be the one that is
// gone, neither is.
func TestDiffDoesNotGuess(t *testing.T) {
	dir := t.TempDir()
	write(t, dir, "twin.txt")
	then := look(t, dir)
	must(t, os.Remove(filepath.Join(dir, "twin.txt")))
	for _, name := range []string{"one.txt", "two.txt"} {
		must(t, os.WriteFile(filepath.Join(dir, name), []byte("twin.txt"), 0o644))
		must(t, os.Chtimes(filepath.Join(dir, name), time.Unix(1000, 0), time.Unix(1000, 0)))
	}
	if got := Diff(then, look(t, dir)); !slices.Equal(got, []Change{{"one.txt", New, ""}, {"twin.txt", Deleted, ""}, {"two.txt", New, ""}}) {
		t.Errorf("got %+v", got)
	}
}

// TestLookHasALimit: the user may choose a folder of any size.
func TestLookHasALimit(t *testing.T) {
	dir := t.TempDir()
	write(t, dir, "a", "b", "c")
	if _, err := Look(dir, 2); !errors.Is(err, ErrTooLarge) {
		t.Errorf("over the limit: %v", err)
	}
	if folder, err := Look(dir, 3); err != nil || len(folder) != 3 {
		t.Errorf("at the limit: %v, %v", folder, err)
	}
}

func TestLookLinkedRoot(t *testing.T) {
	dir, other := t.TempDir(), t.TempDir()
	link := filepath.Join(t.TempDir(), "selected")
	if err := os.Symlink(dir, link); err != nil && runtime.GOOS == "windows" {
		t.Skip("symbolic links need a privilege (Developer Mode):", err)
	}
	must(t, os.Symlink(dir, link))
	must(t, os.Symlink(other, filepath.Join(dir, "alias")))
	write(t, dir, "note.txt")
	write(t, other, "outside.txt")
	got := look(t, link)
	if len(got) != 2 || got[0].path != "alias" || got[1].path != "note.txt" {
		t.Fatalf("linked root: %+v", got)
	}
	missing := filepath.Join(dir, "missing")
	must(t, os.Symlink(filepath.Join(dir, "absent"), missing))
	if _, err := Look(missing, 10); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("broken root: %v", err)
	}
}
