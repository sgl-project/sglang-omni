package sqlitestore

import (
	"strings"
	"testing"
)

// TestBackupLibraryOnIOS: iOS has no bundled SQLite, and the system's can
// copy a database.
func TestBackupLibraryOnIOS(t *testing.T) {
	path, err := backupLibrary("ios")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(path, "/usr/lib/") {
		t.Fatalf("iOS copies with %s, want the system's SQLite", path)
	}
	sym, release, err := backupSymbols(path)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	for _, name := range []string{"sqlite3_open_v2", "sqlite3_close_v2", "sqlite3_backup_init", "sqlite3_backup_step", "sqlite3_backup_finish"} {
		if _, err := sym(name); err != nil {
			t.Error(err)
		}
	}
}
