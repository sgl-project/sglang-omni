package sqlitestore

import (
	"context"
	"errors"
	"time"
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

// PrepareReplacement is called only before opening any application store.
// Refuse a busy WAL rather than attaching it to a different database.
func PrepareReplacement(ctx context.Context, path string, settings []byte) (err error) {
	db, err := existingDB(ctx, path, true)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	if settings != nil {
		if _, err = db.Execute(ctx, `INSERT INTO documents(key,doc,updated_at)
			VALUES('settings:app',?,?) ON CONFLICT(key) DO UPDATE SET
			doc=excluded.doc,updated_at=excluded.updated_at`, string(settings), time.Now().UnixMilli()); err != nil {
			return err
		}
	}
	rows, err := db.Query(ctx, "PRAGMA wal_checkpoint(TRUNCATE)")
	if err != nil {
		return err
	}
	if len(rows.Values) != 1 || len(rows.Values[0]) != 3 || asInt(rows.Values[0][0]) != 0 {
		return errors.New("close other library users before restoring")
	}
	return nil
}
