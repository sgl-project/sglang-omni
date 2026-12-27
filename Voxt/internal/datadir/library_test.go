package datadir

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func putDoc(t *testing.T, st *sqlitestore.Store, key, doc string) {
	t.Helper()
	if err := st.Documents().Put(context.Background(), key, []byte(doc)); err != nil {
		t.Fatal(err)
	}
}

func docs(t *testing.T, dir string, keys ...string) []string {
	t.Helper()
	st, err := sqlitestore.Open(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	var out []string
	for _, k := range keys {
		doc, _, err := st.Documents().Get(context.Background(), k)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, string(doc))
	}
	return out
}

// One Mac exports its library while Voxt runs; the other imports it at
// its next start, with the paths pointing at its own data folder and its
// own library kept beside.
func TestLibraryExportImport(t *testing.T) {
	ctx := context.Background()
	macA, macB := t.TempDir(), t.TempDir()
	st, err := sqlitestore.Open(ctx, macA)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	putDoc(t, st, "settings:app", `{"from":"A"}`)
	pathDoc, err := json.Marshal(map[string]string{"audio": macA + "/audio/a.wav"})
	if err != nil {
		t.Fatal(err)
	}
	putDoc(t, st, "test:path", string(pathDoc))
	file := filepath.Join(t.TempDir(), "voxt.voxtlibrary")
	if err := ExportLibrary(ctx, macA, file, nil); err != nil {
		t.Fatal(err)
	}
	putDoc(t, st, "settings:app", `{"from":"A, after the export"}`)

	other, err := sqlitestore.Open(ctx, macB)
	if err != nil {
		t.Fatal(err)
	}
	putDoc(t, other, "settings:app", `{"from":"B"}`)
	other.Close()
	if err := StageImport(ctx, macB, file, false); err != nil {
		t.Fatal(err)
	}
	if got := docs(t, macB, "settings:app")[0]; got != `{"from":"B"}` {
		t.Fatalf("staging changed the library before the restart: %s", got)
	}
	if got, err := Resolve(macB); err != nil || got != macB {
		t.Fatalf("Resolve = %q, %v", got, err)
	}
	got := docs(t, macB, "settings:app", "test:path")
	wantPath, err := json.Marshal(map[string]string{"audio": filepath.Join(macB, "audio", "a.wav")})
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != `{"from":"A"}` || got[1] != string(wantPath) {
		t.Errorf("imported %q", got)
	}
	for _, name := range []string{ImportFile, importedDB} {
		if _, err := os.Stat(filepath.Join(macB, name)); !os.IsNotExist(err) {
			t.Errorf("%s is still there", name)
		}
	}
	kept := t.TempDir()
	if err := os.Rename(filepath.Join(macB, BeforeImport), filepath.Join(kept, sqlitestore.FileName)); err != nil {
		t.Fatal(err)
	}
	if got := docs(t, kept, "settings:app")[0]; got != `{"from":"B"}` {
		t.Errorf("the replaced library = %s", got)
	}
}

func TestStageImportRefusesOtherFiles(t *testing.T) {
	dir := t.TempDir()
	openDB(t, dir)
	notes := filepath.Join(t.TempDir(), "notes.voxtlibrary")
	write(t, filepath.Dir(notes), map[string]string{"notes.voxtlibrary": "not a database"})
	if err := StageImport(context.Background(), dir, notes, false); err == nil {
		t.Fatal("StageImport accepted a text file")
	}
	for _, name := range []string{ImportFile, importedDB} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Errorf("%s was left after a refused import", name)
		}
	}
}

// A sound SQLite file of another app, at a schema version Voxt reads, is
// refused too: the library stays as it was after the restart.
func TestStageImportRefusesForeignSQLite(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	st, err := sqlitestore.Open(ctx, dir)
	if err != nil {
		t.Fatal(err)
	}
	putDoc(t, st, "settings:app", `{"from":"mine"}`)
	st.Close()
	foreign := filepath.Join(t.TempDir(), "other.voxtlibrary")
	db, err := sqlite.Open(ctx, foreign, sqlite.OpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Execute(ctx, "CREATE TABLE notes (x)"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Execute(ctx, fmt.Sprintf("PRAGMA user_version = %d", sqlitestore.Version())); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, dir, foreign, false); err == nil {
		t.Fatal("StageImport accepted another app's SQLite file")
	}
	if _, err := Resolve(dir); err != nil {
		t.Fatal(err)
	}
	if got := docs(t, dir, "settings:app")[0]; got != `{"from":"mine"}` {
		t.Errorf("the library after the refused import: %s", got)
	}
	for _, name := range []string{ImportFile, importedDB} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Errorf("%s was left after a refused import", name)
		}
	}
}

func TestLibraryKeysStayOutOfOrdinaryCopies(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	db, err := sqlitestore.Open(ctx, dir)
	if err != nil {
		t.Fatal(err)
	}
	// An older app could have imported a transfer file as its live database.
	putDoc(t, db, "keys:portable", `{"llm.openai":"stale-key-for-test"}`)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	plain := filepath.Join(t.TempDir(), "plain.voxtlibrary")
	if err := ExportLibrary(ctx, dir, plain, nil); err != nil {
		t.Fatal(err)
	}
	other := t.TempDir()
	source := filepath.Join(dir, sqlitestore.FileName)
	if _, err := copyVerified(source, filepath.Join(other, sqlitestore.FileName)); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, other, source, false); err != nil {
		t.Fatal(err)
	}
	if raw, err := os.ReadFile(filepath.Join(other, importedDB)); err != nil || bytes.Contains(raw, []byte("stale-key-for-test")) {
		t.Fatal("staged keys without consent")
	}
	_, keys, err := ResolveWithLibraryKeys(other)
	if err != nil || keys != nil {
		t.Fatalf("import without consent: %v", err)
	}
	for _, path := range []string{plain, filepath.Join(other, sqlitestore.FileName), filepath.Join(other, BeforeImport)} {
		data, err := os.ReadFile(path)
		if err != nil || bytes.Contains(data, []byte("stale-key-for-test")) {
			t.Fatalf("transfer data left in %s: %v", path, err)
		}
	}
	if got := docs(t, dir, "keys:portable")[0]; got == "" {
		t.Fatal("changed source file")
	}
}

func TestFailedLibrarySwapDoesNotReturnKeys(t *testing.T) {
	ctx := t.Context()
	dir, source := t.TempDir(), t.TempDir()
	db, err := sqlitestore.Open(ctx, source)
	if err != nil {
		t.Fatal(err)
	}
	putDoc(t, db, "keys:portable", `{"llm.openai":"example-key"}`)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, dir, filepath.Join(source, sqlitestore.FileName), true); err != nil {
		t.Fatal(err)
	}
	// No current database to move aside, so installation must fail.
	_, keys, err := ResolveWithLibraryKeys(dir)
	if err != nil || keys != nil {
		t.Fatalf("failed swap returned keys: %v", err)
	}
}
