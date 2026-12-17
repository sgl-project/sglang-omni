package datadir

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// ExportSnapshot takes a consistent snapshot even when another reader
// pins WAL pages. The destination is replaced only after verification.
func ExportSnapshot(ctx context.Context, db, dst string) error {
	dataDir := filepath.Dir(db)
	if !strings.EqualFold(filepath.Ext(dst), ".voxtlibrary") {
		return errors.New("choose a .voxtlibrary file")
	}
	if st, err := os.Lstat(dst); err == nil {
		active, e := os.Stat(db)
		if e != nil {
			return e
		}
		if !st.Mode().IsRegular() || os.SameFile(st, active) {
			return errors.New("choose a separate file for the backup")
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := checkSideFiles(dst); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(filepath.Dir(dst), ".voxt-export-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	snap := filepath.Join(tmp, "library.db")
	if err := sqlitestore.BackupFile(ctx, db, snap); err != nil {
		return err
	}
	if _, err := sqlitestore.RewritePaths(ctx, snap, dataDir, exportedRoot); err != nil {
		return err
	}
	if _, err := sqlitestore.CheckFile(ctx, snap); err != nil {
		return err
	}
	if err := standalone(ctx, snap, nil); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return os.Rename(snap, dst)
}

func standalone(ctx context.Context, path string, preferences []byte) error {
	if err := sqlitestore.PrepareReplacement(ctx, path, preferences); err != nil {
		return err
	}
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if _, err := os.Lstat(path + suffix); !errors.Is(err, os.ErrNotExist) {
			return errors.New("the library is still in use")
		}
	}
	return nil
}
