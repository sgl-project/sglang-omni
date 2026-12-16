package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"github.com/egoist/mygo/plugins/sqlite"
	"strings"
	"sync"
)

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

var referenceSchemas sync.Map

func schemaSQL(ctx context.Context, db *sqlite.DB) (map[string]string, error) {
	rows, err := db.Query(ctx, `SELECT type,name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY type,name`)
	if err != nil {
		return nil, err
	}
	result := map[string]string{}
	for _, r := range rows.Values {
		k := asString(r[0]) + ":" + asString(r[1])
		result[k] = strings.Join(strings.Fields(asString(r[2])), " ")
	}
	return result, nil
}

func referenceSchema(ctx context.Context, v int) (map[string]string, error) {
	if s, ok := referenceSchemas.Load(v); ok {
		return s.(map[string]string), nil
	}
	mem, err := sqlite.Open(ctx, ":memory:", sqlite.OpenOptions{})
	if err != nil {
		return nil, err
	}
	defer mem.Close()
	for _, m := range migrations[:v] {
		for _, s := range m.statements {
			if _, err := mem.Execute(ctx, s); err != nil {
				return nil, err
			}
		}
	}
	ref, err := schemaSQL(ctx, mem)
	if err == nil {
		referenceSchemas.Store(v, ref)
	}
	return ref, err
}

func validateLibrarySchema(ctx context.Context, db *sqlite.DB, v int) error {
	if err := checkTransferTables(ctx, db, v); err != nil {
		return err
	}
	got, err := schemaSQL(ctx, db)
	if err != nil {
		return err
	}
	expected, err := referenceSchema(ctx, v)
	if err != nil {
		return err
	}
	if len(got) != len(expected) {
		return errors.New("unexpected tables or triggers in the library")
	}
	for k, q := range expected {
		if got[k] == q {
			continue
		}
		// Old apps did not mention typed_text in the FTS declaration.
		if k == "table:history_fts" && v < 13 && got[k] == strings.Replace(q, ", typed_text, ", ", ", 1) {
			continue
		}
		return fmt.Errorf("unexpected Voxt schema for %s", k)
	}
	return nil
}
