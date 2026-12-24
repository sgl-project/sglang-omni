package sqlitestore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ReadPortableRaw reads only the portable documents and dictionary terms from
// a Voxt SQLite library in strict read-only mode (trusted_schema=OFF,
// query_only=ON). Unlike CheckFile + Open, it accepts libraries from newer app
// versions (higher PRAGMA user_version or additional tables/columns) while
// still rejecting corrupt or foreign SQLite files missing Voxt's core tables.
func ReadPortableRaw(ctx context.Context, path string, docKeys []string) (version int, docs map[string][]byte, terms []store.Term, err error) {
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{ReadOnly: true})
	if err != nil {
		return 0, nil, nil, err
	}
	defer func() { err = errors.Join(err, db.Close()) }()

	if _, err := db.Query(ctx, "PRAGMA trusted_schema=OFF"); err != nil {
		return 0, nil, nil, err
	}
	if _, err := db.Query(ctx, "PRAGMA query_only=ON"); err != nil {
		return 0, nil, nil, err
	}

	rows, err := db.Query(ctx, "PRAGMA integrity_check")
	if err != nil {
		return 0, nil, nil, err
	}
	if len(rows.Values) == 0 || asString(rows.Values[0][0]) != "ok" {
		var msgs []string
		for _, r := range rows.Values {
			msgs = append(msgs, asString(r[0]))
		}
		return 0, nil, nil, fmt.Errorf("sqlitestore: %s: integrity check: %s", path, strings.Join(msgs, "; "))
	}

	version, err = userVersion(ctx, db)
	if err != nil {
		return 0, nil, nil, err
	}
	if version < 1 {
		return 0, nil, nil, fmt.Errorf("not a Voxt library (schema %d)", version)
	}

	if err := requireTableColumns(ctx, db, "documents", []string{"key", "doc"}); err != nil {
		return 0, nil, nil, err
	}
	if err := requireTableColumns(ctx, db, "dictionary_terms", []string{"term", "aliases", "enabled"}); err != nil {
		return 0, nil, nil, err
	}

	docs = map[string][]byte{}
	repo := &documentRepo{db: db}
	for _, key := range docKeys {
		raw, ok, gerr := repo.Get(ctx, key)
		if gerr != nil {
			return 0, nil, nil, gerr
		}
		if ok {
			docs[key] = raw
		}
	}

	termCols, err := tableColumns(ctx, db, "dictionary_terms")
	if err != nil {
		return 0, nil, nil, err
	}
	hasProfiles := false
	if termCols["profile_id"] {
		if err := requireTableColumns(ctx, db, "dictionary_profiles", []string{"id", "active"}); err == nil {
			hasProfiles = true
		}
	}

	selectCols := []string{"term", "aliases", "enabled"}
	if termCols["id"] {
		selectCols = append(selectCols, "id")
	} else {
		selectCols = append(selectCols, "''")
	}
	if termCols["note"] {
		selectCols = append(selectCols, "note")
	} else {
		selectCols = append(selectCols, "''")
	}
	if termCols["created_at"] {
		selectCols = append(selectCols, "created_at")
	} else {
		selectCols = append(selectCols, "NULL")
	}
	if termCols["updated_at"] {
		selectCols = append(selectCols, "updated_at")
	} else {
		selectCols = append(selectCols, "NULL")
	}

	query := `SELECT ` + strings.Join(selectCols, ", ") + ` FROM dictionary_terms`
	if hasProfiles {
		query += ` WHERE profile_id = (SELECT id FROM dictionary_profiles WHERE active = 1)`
	}
	tRows, err := db.Query(ctx, query)
	if err != nil {
		return 0, nil, nil, err
	}
	for _, r := range tRows.Values {
		t := store.Term{
			Term:      asString(r[0]),
			Enabled:   asInt(r[2]) != 0,
			ID:        asString(r[3]),
			Note:      asString(r[4]),
			CreatedAt: fromMS(r[5]),
			UpdatedAt: fromMS(r[6]),
		}
		_ = json.Unmarshal(asBytes(r[1]), &t.Aliases)
		if len(t.Aliases) == 0 {
			t.Aliases = nil
		}
		terms = append(terms, t)
	}
	return version, docs, terms, nil
}

func tableColumns(ctx context.Context, db *sqlite.DB, table string) (map[string]bool, error) {
	rows, err := db.Query(ctx, `PRAGMA table_info(`+table+`)`)
	if err != nil {
		return nil, err
	}
	cols := map[string]bool{}
	for _, r := range rows.Values {
		if len(r) >= 2 {
			cols[strings.ToLower(asString(r[1]))] = true
		}
	}
	return cols, nil
}

func requireTableColumns(ctx context.Context, db *sqlite.DB, table string, required []string) error {
	cols, err := tableColumns(ctx, db, table)
	if err != nil {
		return err
	}
	if len(cols) == 0 {
		return fmt.Errorf("not a Voxt library (missing table %s)", table)
	}
	for _, col := range required {
		if !cols[strings.ToLower(col)] {
			return fmt.Errorf("not a Voxt library (missing column %s.%s)", table, col)
		}
	}
	return nil
}
