package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestBackupRetryKeepsFirstSnapshot(t *testing.T) {
	dir := t.TempDir()
	s := openTest(t, dir)
	path := s.Path()
	bak := fmt.Sprintf("%s.bak-%d", path, Version())
	for _, value := range []string{"first", "second"} {
		if err := s.Documents().Put(ctx, "k", []byte(fmt.Sprintf(`{"value":%q}`, value))); err != nil {
			t.Fatal(err)
		}
		if err := backupBeforeMigration(ctx, path, Version()); err != nil {
			t.Fatal(err)
		}
	}
	extra, err := filepath.Glob(bak + "-*")
	if err != nil || len(extra) != 1 {
		t.Fatalf("expected one alternate backup, got %v, %v", extra, err)
	}
	for file, want := range map[string]string{bak: "first", extra[0]: "second"} {
		d := t.TempDir()
		if err := os.Rename(file, filepath.Join(d, FileName)); err != nil {
			t.Fatal(err)
		}
		doc, ok, err := openTest(t, d).Documents().Get(ctx, "k")
		if err != nil || !ok || string(doc) != fmt.Sprintf(`{"value":%q}`, want) {
			t.Fatalf("backup %s has %q, %v", file, doc, err)
		}
	}
}

func TestBackupFailureLeavesNoPartialSnapshot(t *testing.T) {
	db := openTest(t, t.TempDir())
	dir := t.TempDir()
	out := filepath.Join(dir, "it's a backup.db")
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err := BackupFile(canceled, db.Path(), out); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled backup: %v", err)
	}
	if err := BackupFile(ctx, filepath.Join(dir, "missing"), out); err == nil {
		t.Fatal("missing source accepted")
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatalf("backup left files after failure: %v, %v", files, err)
	}
	if err := os.WriteFile(out, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := BackupFile(ctx, db.Path(), out); !errors.Is(err, os.ErrExist) {
		t.Fatalf("unexpected result for existing destination: %v", err)
	}
	if got, err := os.ReadFile(out); err != nil || string(got) != "keep" {
		t.Fatalf("backup destination changed: %q, %v", got, err)
	}
}
