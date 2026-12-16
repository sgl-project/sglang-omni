package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/ebitengine/purego"
	"github.com/egoist/mygo/plugins/sqlite"
)

// BackupFile binds the SQLite online backup API exported by the same
// bundled library as the store. Neither a checkpoint nor a copy of an open
// main file is a snapshot. Keep both handles private to this operation.
func BackupFile(ctx context.Context, src, dst string) (err error) {
	if err = ctx.Err(); err != nil {
		return err
	}
	if err = sqlite.Load(); err != nil {
		return err
	}
	path, err := sqlite.LibraryPath()
	if err != nil {
		return err
	}
	sym, release, err := backupSymbols(path)
	if err != nil {
		return err
	}
	defer release()
	var open func(string, *uintptr, int32, uintptr) int32
	var closeDB func(uintptr) int32
	var initCopy func(uintptr, string, uintptr, string) uintptr
	var step func(uintptr, int32) int32
	var finish func(uintptr) int32
	for name, fn := range map[string]any{"sqlite3_open_v2": &open, "sqlite3_close_v2": &closeDB, "sqlite3_backup_init": &initCopy, "sqlite3_backup_step": &step, "sqlite3_backup_finish": &finish} {
		addr, e := sym(name)
		if e != nil {
			return e
		}
		purego.RegisterFunc(fn, addr)
	}
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			if e := os.Remove(dst); e != nil && !errors.Is(e, os.ErrNotExist) {
				err = errors.Join(err, e)
			}
		}
	}()
	if err = f.Close(); err != nil {
		return err
	}
	var in, out uintptr
	for _, item := range []struct {
		db    *uintptr
		file  string
		flags int32
	}{{&in, src, 1}, {&out, dst, 2}} {
		rc := open(item.file, item.db, item.flags|0x10000, 0)
		if *item.db != 0 {
			defer func(h uintptr) {
				if rc := closeDB(h); rc != 0 {
					err = errors.Join(err, fmt.Errorf("closing snapshot: sqlite %d", rc))
				}
			}(*item.db)
		}
		if rc != 0 {
			return fmt.Errorf("opening snapshot: sqlite %d", rc)
		}
	}
	copyHandle := initCopy(out, "main", in, "main")
	if copyHandle == 0 {
		return errors.New("could not start an online backup")
	}
	defer func() {
		if rc := finish(copyHandle); rc != 0 {
			err = errors.Join(err, fmt.Errorf("finishing snapshot: sqlite %d", rc))
		}
	}()
	limit := time.NewTimer(2 * time.Minute)
	defer limit.Stop()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-limit.C:
			return errors.New("database remained busy during export")
		default:
		}
		switch rc := step(copyHandle, 256); rc {
		case 101:
			return nil
		case 0:
			continue
		case 5, 6:
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(25 * time.Millisecond):
			}
		default:
			return fmt.Errorf("copying snapshot: sqlite %d", rc)
		}
	}
}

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
		return ErrChanged
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	target := fmt.Sprintf("%s.bak-%d", path, current)
	// Keep the first restore point even after a failed upgrade and retry.
	if _, e := os.Lstat(target); e == nil {
		target += "-" + filepath.Base(dir)[len(".voxt-upgrade-"):]
	} else if !errors.Is(e, os.ErrNotExist) {
		return e
	}
	return os.Rename(tmp, target)
}
