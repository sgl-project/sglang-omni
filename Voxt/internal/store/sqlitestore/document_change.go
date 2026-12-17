package sqlitestore

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"time"

	"github.com/egoist/mygo/plugins/sqlite"
)

// DocumentChange uses nil for an absent document before or after the edit.
type DocumentChange struct {
	Key           string
	Before, After []byte
}

// ChangeDocuments writes a reviewed batch to a current, existing library.
// All preconditions run within the same SQLite transaction as the edits.
func ChangeDocuments(ctx context.Context, path string, changes ...DocumentChange) (err error) {
	st, err := os.Lstat(path)
	if err != nil || !st.Mode().IsRegular() || st.Size() < 100 {
		return errors.New("expected an existing library")
	}
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	if _, err = db.Query(ctx, "PRAGMA trusted_schema=OFF"); err != nil {
		return err
	}
	query := []sqlite.Statement{
		{SQL: "CREATE TEMP TABLE reviewed (ok INTEGER NOT NULL CHECK(ok=1))"},
		{SQL: `INSERT INTO reviewed SELECT
			(SELECT user_version FROM pragma_user_version)=?
			AND EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents')
			AND (SELECT count(*) FROM pragma_table_info('documents'))=3
			AND EXISTS(SELECT 1 FROM pragma_table_info('documents') WHERE name='key' AND type='TEXT' AND pk=1)
			AND EXISTS(SELECT 1 FROM pragma_table_info('documents') WHERE name='doc' AND type='TEXT' AND "notnull"=1)
			AND EXISTS(SELECT 1 FROM pragma_table_info('documents') WHERE name='updated_at' AND type='INTEGER')
			AND NOT EXISTS(SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='documents')`, Args: []any{Version()}},
	}
	seen := map[string]bool{}
	for _, d := range changes {
		if d.Key == "" || seen[d.Key] || d.After != nil && !json.Valid(d.After) {
			return errors.New("invalid document change")
		}
		seen[d.Key] = true
		var before any
		if d.Before != nil {
			before = string(d.Before)
		}
		query = append(query, sqlite.Statement{
			SQL: `INSERT INTO reviewed SELECT (SELECT doc FROM documents WHERE key=?) IS ?`, Args: []any{d.Key, before},
		})
	}
	for _, d := range changes {
		q := sqlite.Statement{SQL: "DELETE FROM documents WHERE key=?", Args: []any{d.Key}}
		if d.After != nil {
			q = sqlite.Statement{SQL: `INSERT INTO documents(key,doc,updated_at) VALUES(?,?,?)
				ON CONFLICT(key) DO UPDATE SET doc=excluded.doc, updated_at=excluded.updated_at`,
				Args: []any{d.Key, string(d.After), time.Now().UnixMilli()}}
		}
		query = append(query, q)
	}
	_, err = db.Transaction(ctx, query)
	return err
}
