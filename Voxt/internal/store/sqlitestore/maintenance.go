package sqlitestore

// Maintenance: counts for Settings → Storage and the self-check, and, for
// moving the data folder (done while the database is closed, at the
// app's next start: the plugin refuses VACUUM INTO), the path rewrite of a
// copied database and an integrity check. (From AudioSmith's
// sqlitestore/maintenance.go; its usage statistics are not VoxtNew's.)

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Stats counts the records of the library.
type Stats struct {
	History    int // entries of every kind
	Dictionary int // terms
}

// Stats counts the records.
func (s *Store) Stats(ctx context.Context) (Stats, error) {
	var st Stats
	rows, err := s.db.Query(ctx, `SELECT (SELECT COUNT(*) FROM history), (SELECT COUNT(*) FROM dictionary_terms)`)
	if err != nil {
		return st, wrap("stats", err)
	}
	if len(rows.Values) == 1 {
		st.History, st.Dictionary = int(asInt(rows.Values[0][0])), int(asInt(rows.Values[0][1]))
	}
	return st, nil
}

// CheckFile opens the database at path, runs SQLite's integrity check,
// makes sure it is a Voxt library (the first migration's tables) and
// reports the schema version it has.
func CheckFile(ctx context.Context, path string) (int, error) {
	db, err := existingDB(ctx, path, false)
	if err != nil {
		return 0, err
	}
	defer db.Close()
	rows, err := db.Query(ctx, "PRAGMA integrity_check")
	if err != nil {
		return 0, err
	}
	if len(rows.Values) == 0 || asString(rows.Values[0][0]) != "ok" {
		var msgs []string
		for _, r := range rows.Values {
			msgs = append(msgs, asString(r[0]))
		}
		return 0, fmt.Errorf("sqlitestore: %s: integrity check: %s", path, strings.Join(msgs, "; "))
	}
	v, err := userVersion(ctx, db)
	if err != nil {
		return 0, err
	}
	return v, validateLibrarySchema(ctx, db, v)
}

// RewritePaths replaces the folder oldDir by newDir at the start of the
// paths the database at path holds in its text columns (as plain text,
// or inside JSON strings), so that a copied data folder points at its
// own files. Full-text indexes follow through their triggers. It
// returns how many rows changed.
func RewritePaths(ctx context.Context, path, oldDir, newDir string) (int64, error) {
	oldDir, newDir = strings.TrimRight(oldDir, "/\\"), strings.TrimRight(newDir, "/\\")
	if oldDir == "" || newDir == "" || oldDir == newDir {
		return 0, errors.New("sqlitestore: RewritePaths needs two different folders")
	}
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{})
	if err != nil {
		return 0, err
	}
	defer db.Close()
	tables, err := db.Query(ctx, `SELECT name FROM sqlite_master WHERE type = 'table' AND sql NOT LIKE 'CREATE VIRTUAL%'
		AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '%_fts%'`)
	if err != nil {
		return 0, err
	}
	// Escape each side independently. A backslash in the destination
	// must never become an unescaped character in a JSON string.
	sep := func(path string) string {
		if strings.Contains(path, "\\") {
			return "\\"
		}
		return "/"
	}
	oldSep, newSep := sep(oldDir), sep(newDir)
	var stmts []sqlite.Statement
	for _, t := range tables.Values {
		table := asString(t[0])
		cols, err := db.Query(ctx, fmt.Sprintf("PRAGMA table_info(%q)", table))
		if err != nil {
			return 0, err
		}
		for _, c := range cols.Values {
			col, typ := asString(c[1]), strings.ToUpper(asString(c[2]))
			if typ != "TEXT" && typ != "" {
				continue
			}
			isDoc := table == "documents" && col == "doc"
			if table == "documents" && !isDoc {
				continue
			}
			from, to := oldDir+oldSep, newDir+newSep
			if isDoc {
				changes, err := rewriteJSONPaths(ctx, db, oldDir, newDir, oldSep, newSep)
				if err != nil {
					return 0, err
				}
				stmts = append(stmts, changes...)
				continue
			}
			if oldSep == "\\" {
				alt := oldDir + "/"
				stmts = append(stmts, sqlite.Statement{SQL: fmt.Sprintf("UPDATE %q SET %q = replace(%q, ?, ?) WHERE instr(%q, ?) > 0", table, col, col, col), Args: []any{alt, to, alt}})
			}
			if oldSep != newSep {
				stmts = append(stmts, sqlite.Statement{SQL: fmt.Sprintf("UPDATE %q SET %q = ? || replace(substr(%q, length(?) + 1), ?, ?) WHERE instr(%q, ?) = 1", table, col, col, col), Args: []any{to, from, oldSep, newSep, from}})
			}
			stmts = append(stmts, sqlite.Statement{SQL: fmt.Sprintf("UPDATE %q SET %q = replace(%q, ?, ?) WHERE instr(%q, ?) > 0", table, col, col, col), Args: []any{from, to, from}},
				sqlite.Statement{SQL: fmt.Sprintf("UPDATE %q SET %q = ? WHERE %q = ?", table, col, col), Args: []any{newDir, oldDir}})
		}
	}
	if len(stmts) == 0 {
		return 0, nil
	}
	res, err := db.Transaction(ctx, stmts)
	if err != nil {
		return 0, err
	}
	var n int64
	for _, r := range res {
		n += r.Changes
	}
	return n, nil
}

// EditLibraryDocuments works on a closed snapshot without migrating it or
// creating a backup. Deleted transfer data must not survive in free pages.
func EditLibraryDocuments(ctx context.Context, path string, edit func(store.Documents) error) (err error) {
	db, err := existingDB(ctx, path, true)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	if _, err := db.Query(ctx, "PRAGMA secure_delete = ON"); err != nil {
		return err
	}
	return edit(&documentRepo{db})
}
