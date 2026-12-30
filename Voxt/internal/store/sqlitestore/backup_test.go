package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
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

func TestOpenMigratesSchemaV13LibraryWithBackup(t *testing.T) {
	if len(migrations) < 14 {
		t.Fatalf("expected at least 14 migrations, got %d", len(migrations))
	}
	dir := t.TempDir()
	path := filepath.Join(dir, FileName)
	raw, err := sqlite.Open(ctx, path, sqlite.OpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 13; i++ {
		for _, stmt := range migrations[i].statements {
			if _, err := raw.Execute(ctx, stmt); err != nil {
				raw.Close()
				t.Fatalf("migration %d failed on %q: %v", i+1, stmt, err)
			}
		}
		if _, err := raw.Query(ctx, fmt.Sprintf("PRAGMA user_version = %d", i+1)); err != nil {
			raw.Close()
			t.Fatal(err)
		}
	}
	if _, err := raw.Execute(ctx, `INSERT OR REPLACE INTO documents(key, doc, updated_at) VALUES ('settings:app', '{"mainLanguage":"zh-Hans"}', 1767052800000)`); err != nil {
		raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Execute(ctx, `INSERT OR IGNORE INTO dictionary_profiles(id, name, active) VALUES ('default', 'Default', 1)`); err != nil {
		raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Execute(ctx, `INSERT OR REPLACE INTO dictionary_terms(profile_id, id, term, aliases, note, enabled, created_at, updated_at) VALUES ('default', 'demo-1', 'Voxt', '[]', '', 1, 1767052800000, 1767052800000)`); err != nil {
		raw.Close()
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}
	s, err := Open(ctx, dir)
	if err != nil {
		t.Fatalf("Open failed migrating v13 library: %v", err)
	}
	defer s.Close()
	bakPath := fmt.Sprintf("%s.bak-13", path)
	if _, err := os.Stat(bakPath); err != nil {
		t.Fatalf("expected v13 backup at %s: %v", bakPath, err)
	}
	ver, err := CheckFile(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	if ver != Version() {
		t.Fatalf("expected schema version %d, got %d", Version(), ver)
	}
	doc, ok, err := s.Documents().Get(ctx, "settings:app")
	if err != nil || !ok || !strings.Contains(string(doc), "zh-Hans") {
		t.Fatalf("settings:app lost during migration: ok=%v doc=%q err=%v", ok, doc, err)
	}
}

func TestIOSBackupUsesStaticSymbolsWithoutDlopen(t *testing.T) {
	data, err := os.ReadFile("backup_ios.go")
	if err != nil {
		t.Fatalf("read backup_ios.go: %v", err)
	}
	src := string(data)
	for _, required := range []string{
		"//go:build ios && cgo",
		"#cgo LDFLAGS: -lsqlite3",
		"sqlite3_open_v2",
		"sqlite3_close_v2",
		"sqlite3_backup_init",
		"sqlite3_backup_step",
		"sqlite3_backup_finish",
	} {
		if !strings.Contains(src, required) {
			t.Errorf("backup_ios.go missing %q", required)
		}
	}
	for _, forbidden := range []string{"Dlopen", "libsqlite3.dylib"} {
		if strings.Contains(src, forbidden) {
			t.Errorf("backup_ios.go must not use %q on iOS", forbidden)
		}
	}
}
