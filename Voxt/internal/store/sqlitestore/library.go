package sqlitestore

import (
	"context"
	"errors"
)

// LibrarySettings loads just the settings document from a checked library.
// A full restore has no dependency on the portable dictionary size limit.
func LibrarySettings(ctx context.Context, path string) ([]byte, error) {
	db, err := existingDB(ctx, path, false)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	rows, err := db.Query(ctx, "SELECT CASE WHEN length(CAST(doc AS blob)) <= ? THEN doc END FROM documents WHERE key='settings:app'", MaxTransferBytes)
	if err != nil || len(rows.Values) == 0 {
		return nil, err
	}
	if len(rows.Values) != 1 || rows.Values[0][0] == nil {
		return nil, errors.New("invalid library settings size")
	}
	return []byte(asString(rows.Values[0][0])), nil
}
