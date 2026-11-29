//go:build !darwin

package datadir

import (
	"context"
	"fmt"

	"github.com/egoist/mygo/plugins/sqlite"
)

// backupDB copies src to snap with the sqlite plugin (no sqlite3 CLI
// here): a checkpoint folds the WAL into the file, then the file copies.
// A write that lands between them is simply not in this snapshot, as with
// any point-in-time backup.
func backupDB(ctx context.Context, src, snap string) error {
	db, err := sqlite.Open(ctx, src, sqlite.OpenOptions{})
	if err != nil {
		return fmt.Errorf("copying the library: %w", err)
	}
	if _, err := db.Query(ctx, "PRAGMA wal_checkpoint(TRUNCATE)"); err != nil {
		db.Close()
		return fmt.Errorf("copying the library: checkpointing: %w", err)
	}
	if err := db.Close(); err != nil {
		return fmt.Errorf("copying the library: %w", err)
	}
	if _, err := copyVerified(src, snap); err != nil {
		return fmt.Errorf("copying the library: %w", err)
	}
	return nil
}
