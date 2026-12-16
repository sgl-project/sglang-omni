package datadir

import (
	"context"
	"errors"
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

func checkSideFiles(path string) error {
	for _, suffix := range []string{"-wal", "-journal", "-shm"} {
		file, err := os.Lstat(path + suffix)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !file.Mode().IsRegular() || (suffix != "-shm" && file.Size() != 0) {
			return errors.New("the library is in use or incomplete, export a new standalone library")
		}
	}
	return nil
}

func checkedLibraryCopy(ctx context.Context, src, candidate string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	info, err := os.Lstat(src)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() < 100 {
		return errors.New("choose a regular Voxt library")
	}
	if err := checkSideFiles(src); err != nil {
		return err
	}
	if _, err := copyVerified(src, candidate); err != nil {
		return err
	}
	end, err := os.Lstat(src)
	if err != nil {
		return err
	}
	if !os.SameFile(info, end) || end.Size() != info.Size() || !end.ModTime().Equal(info.ModTime()) {
		return errors.New("library changed during copy")
	}
	if err := checkSideFiles(src); err != nil {
		return err
	}
	if err := os.Chmod(candidate, 0600); err != nil {
		return err
	}
	_, err = sqlitestore.CheckFile(ctx, candidate)
	return err
}
