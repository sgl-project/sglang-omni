package sqlitestore

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
)

func TestChangeDocumentsRollsBackBatch(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), FileName)
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, stmt := range []string{
		fmt.Sprintf("PRAGMA user_version=%d", Version()),
		`CREATE TABLE documents(key TEXT PRIMARY KEY,doc TEXT NOT NULL CHECK(doc!='2'),updated_at INTEGER NOT NULL)`,
		`INSERT INTO documents VALUES ('a','0',0)`,
	} {
		if _, err := db.Execute(ctx, stmt); err != nil {
			t.Fatal(err)
		}
	}
	first := DocumentChange{Key: "a", Before: []byte("0"), After: []byte("1")}
	second := DocumentChange{Key: "b", After: []byte("2")}
	check := func(want string) {
		t.Helper()
		doc, _, err := ReadDocument(ctx, path, "a")
		if err != nil || string(doc) != want {
			t.Fatalf("expected %s, got %s (%v)", want, doc, err)
		}
	}
	if err := ChangeDocuments(ctx, path, first, second); err == nil {
		t.Fatal("expected second write to fail")
	}
	check("0")
	second.Before, second.After = []byte("0"), []byte("3")
	if err := ChangeDocuments(ctx, path, first, second); err == nil {
		t.Fatal("missing expected prior record accepted")
	}
	check("0")
	second.Before = nil
	if err := ChangeDocuments(ctx, path, first, second); err != nil {
		t.Fatal(err)
	}
	check("1")
	if err := ChangeDocuments(ctx, path, first, second); err == nil {
		t.Fatal("stale batch replayed")
	}
	check("1")
}
