package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

func backupBeforeMigration(ctx context.Context, path string, current int) (err error) {
	dir, err := os.MkdirTemp(filepath.Dir(path), ".voxt-upgrade-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	tmp := filepath.Join(dir, "snapshot")
	if err := BackupFile(ctx, path, tmp); err != nil {
		return err
	}
	version, err := CheckFile(ctx, tmp)
	if err != nil {
		return err
	}
	if version != current {
		return fmt.Errorf("schema version changed during backup from %d to %d", current, version)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	target := fmt.Sprintf("%s.bak-%d", path, current)
	// Keep the first restore point even after a failed upgrade and retry.
	for _, suffix := range []string{"", "-wal", "-shm", "-journal"} {
		if _, e := os.Lstat(target + suffix); e == nil {
			target += "-" + filepath.Base(dir)[len(".voxt-upgrade-"):]
			break
		} else if !errors.Is(e, os.ErrNotExist) {
			return e
		}
	}
	return os.Rename(tmp, target)
}
