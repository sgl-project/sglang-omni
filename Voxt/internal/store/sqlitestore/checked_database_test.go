package sqlitestore

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
)

// An export is one file that is still in WAL mode. The SQLite of iOS cannot open it read-only (code 14). The
// SQLite of these tests can, but leaves the -wal and -shm it had to create: that is what fails here.
func TestReadersOpenAWALModeExportWithoutItsSideFiles(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, FileName)
	if err := PrepareReplacement(t.Context(), path, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if before[18] != 2 {
		t.Fatal("the export is not in WAL mode")
	}
	for name, read := range map[string]func(context.Context, string) error{
		"CheckFile":       func(ctx context.Context, p string) error { _, err := CheckFile(ctx, p); return err },
		"ReadTransfer":    func(ctx context.Context, p string) error { _, err := ReadTransfer(ctx, p); return err },
		"LibrarySettings": func(ctx context.Context, p string) error { _, err := LibrarySettings(ctx, p); return err },
	} {
		t.Run(name, func(t *testing.T) {
			export := filepath.Join(t.TempDir(), "export.voxtlibrary")
			if err := os.WriteFile(export, before, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := read(t.Context(), export); err != nil {
				t.Fatal(err)
			}
			if files, _ := filepath.Glob(export + "*"); len(files) != 1 {
				t.Errorf("left side files: %v", files)
			}
			if after, err := os.ReadFile(export); err != nil || !bytes.Equal(before, after) {
				t.Errorf("reading changed the export (%v)", err)
			}
		})
	}
}

func TestReadersCannotWrite(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	db, err := existingDB(t.Context(), filepath.Join(dir, FileName), false)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := db.Execute(t.Context(), "DELETE FROM documents"); err == nil {
		t.Fatal("a reader changed the library")
	}
}
