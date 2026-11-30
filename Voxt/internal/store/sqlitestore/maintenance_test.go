package sqlitestore

import (
	"context"
	"slices"
	"strconv"
	"testing"
)

// A partial unique index leaves rows outside it without the key the
// store's ON CONFLICT needs, so it does not count.
func TestUniqueColumnIgnoresPartialIndex(t *testing.T) {
	ctx := context.Background()
	s := openTest(t, t.TempDir())
	if _, err := s.db.Execute(ctx, "CREATE TABLE p (id TEXT, done INTEGER)"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.db.Execute(ctx, "CREATE UNIQUE INDEX p_partial ON p(id) WHERE done = 1"); err != nil {
		t.Fatal(err)
	}
	if ok, err := hasUniqueColumn(ctx, s.db, "p", "id"); err != nil || ok {
		t.Fatalf("hasUniqueColumn = %v, %v; a partial index must not count", ok, err)
	}
	if _, err := s.db.Execute(ctx, "CREATE UNIQUE INDEX p_full ON p(id)"); err != nil {
		t.Fatal(err)
	}
	if ok, err := hasUniqueColumn(ctx, s.db, "p", "id"); err != nil || !ok {
		t.Fatalf("hasUniqueColumn = %v, %v; a full index must count", ok, err)
	}
}

func TestCheckFileAcceptsSchemaDictionaryKeys(t *testing.T) {
	tests := []struct {
		version    int
		primaryKey []string
	}{
		{version: 1, primaryKey: []string{"id"}},
		{version: 10, primaryKey: []string{"id"}},
		{version: 11, primaryKey: []string{"profile_id", "id"}},
	}
	for _, test := range tests {
		t.Run(strconv.Itoa(test.version), func(t *testing.T) {
			saved := migrations
			t.Cleanup(func() { migrations = saved })
			migrations = slices.Clone(saved[:test.version])
			s := openTest(t, t.TempDir())

			rows, err := s.db.Query(ctx, `PRAGMA table_info("dictionary_terms")`)
			if err != nil {
				t.Fatal(err)
			}
			positions := make(map[int]string)
			for _, row := range rows.Values {
				if position := int(asInt(row[5])); position > 0 {
					positions[position] = asString(row[1])
				}
			}
			var primaryKey []string
			for position := 1; position <= len(positions); position++ {
				primaryKey = append(primaryKey, positions[position])
			}
			if !slices.Equal(primaryKey, test.primaryKey) {
				t.Fatalf("dictionary_terms primary key = %v, want %v", primaryKey, test.primaryKey)
			}
			if err := s.Close(); err != nil {
				t.Fatal(err)
			}

			migrations = saved
			version, err := CheckFile(ctx, s.Path())
			if err != nil {
				t.Fatalf("CheckFile rejected schema %d before migration: %v", test.version, err)
			}
			if version != test.version {
				t.Fatalf("CheckFile version = %d, want %d", version, test.version)
			}
		})
	}
}
