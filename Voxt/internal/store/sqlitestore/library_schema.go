package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/egoist/mygo/plugins/sqlite"
)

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
