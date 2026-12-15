package harness

import (
	"archive/zip"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func archives(t *testing.T, dir string, want int) []string {
	t.Helper()
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != want {
		t.Fatalf("expected %d backups, got %v: %v", want, files, err)
	}
	var paths []string
	for _, file := range files {
		if filepath.Ext(file.Name()) != ".zip" || file.Type() != 0 {
			t.Fatalf("incomplete backup %s", file.Name())
		}
		paths = append(paths, filepath.Join(dir, file.Name()))
	}
	return paths
}

func TestTaskFolderBackup(t *testing.T) {
	dest := t.TempDir()
	s := fake(t)
	dir := s.cfg.Dir
	for _, sub := range []string{"a", "b", ".trash"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, sub, "原件.txt"), []byte(sub), 0600); err != nil {
			t.Fatal(err)
		}
	}
	say(t, s, "hello")
	until(t, s, "without backup", rested)
	archives(t, dest, 0)
	if err := s.SayWithBackup("work", "", dest); err != nil {
		t.Fatal(err)
	}
	until(t, s, "working", working)
	path := archives(t, dest, 1)[0]
	if err := os.RemoveAll(filepath.Join(dir, "a")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "b", "原件.txt"), []byte("new"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := s.SayWithBackup("more", "", dest); err != nil {
		t.Fatal(err)
	}
	s.Stop()
	until(t, s, "stopped", rested)
	archives(t, dest, 1)
	z, err := zip.OpenReader(path)
	if err != nil {
		t.Fatal(err)
	}
	defer z.Close()
	if len(z.File) != 4 {
		t.Fatalf("unexpected entries: %v", z.File)
	}
	for _, sub := range []string{"a", "b"} {
		src, err := z.Open(sub + "/原件.txt")
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(src)
		src.Close()
		if err != nil || string(data) != sub {
			t.Fatalf("%s: %q %v", sub, data, err)
		}
	}
}

func TestBackupFailsBeforePrompt(t *testing.T) {
	dest := t.TempDir()
	s := fake(t, func(cfg *Config) { cfg.BackupDir = dest })
	link := filepath.Join(s.cfg.Dir, "link")
	if err := os.Symlink(t.TempDir(), link); err != nil {
		t.Fatal(err)
	}
	say(t, s, "work")
	if n := until(t, s, "refused", rested); n.State != Failed || n.Reason != ReasonBackup || n.ID != "" || len(n.Steps) != 0 {
		t.Fatalf("started without backup: %+v", n)
	}
	archives(t, dest, 0)
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := s.saveFolder(filepath.Join(s.cfg.Dir, "inside")); err == nil {
		t.Fatal("accepted a backup inside the task folder")
	}
	if _, err := os.Stat(filepath.Join(s.cfg.Dir, "inside")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created a folder in the source")
	}
}

func TestBackupCancelled(t *testing.T) {
	s := fake(t)
	if err := os.WriteFile(filepath.Join(s.cfg.Dir, "a"), []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	s.snap.State = Stopping
	dest := t.TempDir()
	if err := s.saveFolder(dest); !errors.Is(err, context.Canceled) {
		t.Fatalf("did not cancel: %v", err)
	}
	archives(t, dest, 0)
}

func TestBackupLimits(t *testing.T) {
	s := fake(t)
	dir, dest := s.cfg.Dir, t.TempDir()
	t.Setenv("HOME", dir)
	if err := s.saveFolder(dest); err == nil {
		t.Fatal("accepted the entire home folder")
	}
	t.Setenv("HOME", t.TempDir())
	for _, tc := range []struct {
		dir  string
		size int64
	}{{dir, 256<<20 + 1}, {dest, 1 << 30}} {
		file := filepath.Join(tc.dir, "large.zip")
		if err := os.WriteFile(file, []byte("a"), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(file, tc.size); err != nil {
			t.Fatal(err)
		}
		if err := s.saveFolder(dest); err == nil {
			t.Fatalf("accepted oversized backup at %s", file)
		}
		if err := os.Truncate(file, 1); err != nil {
			t.Fatal(err)
		}
	}
	archives(t, dest, 1)
}
