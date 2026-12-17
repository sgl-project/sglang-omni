package datadir

import (
	"context"
	"os"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// A user-selected .voxtlibrary is a standalone snapshot. SQLite can
// create -wal and -shm on a read-only open. Work only on a private copy
// so those side files never appear in the source's cloud folder.
func ReadLibraryConfiguration(ctx context.Context, src string) (sqlitestore.TransferData, []byte, error) {
	var empty sqlitestore.TransferData
	dir, err := os.MkdirTemp("", "voxt-read-")
	if err != nil {
		return empty, nil, err
	}
	defer os.RemoveAll(dir)
	file := filepath.Join(dir, importedDB)
	if err := checkedLibraryCopy(ctx, src, file); err != nil {
		return empty, nil, err
	}
	sum, err := fileHash(file)
	if err != nil {
		return empty, nil, err
	}
	data, err := sqlitestore.ReadTransfer(ctx, file)
	return data, sum, err
}
