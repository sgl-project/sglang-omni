package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/egoist/mygo/plugins/sqlite"
)

const MaxTransferBytes = 32 << 20

func existingDB(ctx context.Context, path string, write bool) (*sqlite.DB, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() < 100 {
		return nil, errors.New("expected a regular SQLite database")
	}
	// A read-only connection to a standalone WAL-mode file without side files needs to
	// create -shm, which iOS's system libsqlite3 refuses with code 14 (SQLITE_CANTOPEN).
	// Open read-write when no -wal exists (falling back to ReadOnly if the path is not writable),
	// and enforce PRAGMA query_only=ON for all read-only callers so readers can never mutate.
	_, walErr := os.Lstat(path + "-wal")
	readOnly := !write && walErr == nil
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{ReadOnly: readOnly})
	if err != nil && !write && !readOnly {
		db, err = sqlite.Open(ctx, path, sqlite.OpenOptions{ReadOnly: true})
	}
	if err != nil {
		return nil, err
	}
	if !write {
		if _, err = db.Query(ctx, "PRAGMA query_only=ON"); err != nil {
			db.Close()
			return nil, err
		}
	}
	if _, err = db.Query(ctx, "PRAGMA trusted_schema=OFF"); err != nil {
		db.Close()
		return nil, err
	}
	return db, nil
}

// The schema contract is derived from the shipped migrations. A foreign
// database with three familiar table names must never become our library.
func checkTransferTables(ctx context.Context, db *sqlite.DB, v int) error {
	if v < 1 || v > Version() {
		return fmt.Errorf("unsupported Voxt database version %d", v)
	}
	checks := []struct{ name, cols, pk string }{
		{"documents", "key,doc,updated_at", "key"},
		{"history", "seq,id,kind,created_at,raw_text,result", "seq"},
		{"dictionary_terms", "id,term,aliases,note,enabled,created_at,updated_at", "id"},
	}
	if v >= 11 {
		checks[2].pk = "profile_id,id"
		checks = append(checks, struct{ name, cols, pk string }{"dictionary_profiles", "id,name,active", "id"})
	}
	for _, c := range checks {
		rows, err := db.Query(ctx, `SELECT name,pk FROM pragma_table_info(?) WHERE EXISTS
            (SELECT 1 FROM sqlite_schema WHERE type='table' AND name=? AND sql NOT LIKE 'CREATE VIRTUAL%')`, c.name, c.name)
		if err != nil {
			return err
		}
		cols, pk := map[string]bool{}, map[int64]string{}
		for _, r := range rows.Values {
			col := asString(r[0])
			cols[col] = true
			if n := asInt(r[1]); n != 0 {
				pk[n] = col
			}
		}
		for _, col := range strings.Split(c.cols, ",") {
			if !cols[col] {
				return fmt.Errorf("missing Voxt column %s.%s", c.name, col)
			}
		}
		keys := strings.Split(c.pk, ",")
		if len(keys) != len(pk) {
			return errors.New("invalid Voxt table key")
		}
		for i, key := range keys {
			if pk[int64(i+1)] != key {
				return errors.New("invalid Voxt primary key")
			}
		}
	}
	rows, err := db.Query(ctx, `SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND tbl_name IN
        ('documents','dictionary_terms','dictionary_profiles')`)
	if err != nil {
		return err
	}
	if asInt(rows.Values[0][0]) != 0 {
		return errors.New("unexpected configuration trigger")
	}
	return nil
}
