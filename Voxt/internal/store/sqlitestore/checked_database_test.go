package sqlitestore

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
)

// An export is a standalone file in WAL mode without side files. iOS's system SQLite refuses
// to open it read-only (code 14). On macOS/bundled SQLite, opening read-only leaves behind
// newly created -wal/-shm side files, which this test catches across all four readers.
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
		"ReadPortableRaw": func(ctx context.Context, p string) error {
			_, _, _, err := ReadPortableRaw(ctx, p, []string{"settings:app"})
			return err
		},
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

func TestReadOnlyFileFallbackSucceeds(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, FileName)
	raw, err := sqlite.Open(t.Context(), path, sqlite.OpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.Query(t.Context(), "PRAGMA journal_mode = DELETE"); err != nil {
		raw.Close()
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o400); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(path, 0o600)

	db, err := existingDB(t.Context(), path, false)
	if err != nil {
		t.Fatalf("expected ReadOnly fallback to open 0400 DELETE-mode DB, got: %v", err)
	}
	defer db.Close()
	if _, err := db.Query(t.Context(), "SELECT count(*) FROM documents"); err != nil {
		t.Fatalf("read query failed on read-only fallback: %v", err)
	}
}
