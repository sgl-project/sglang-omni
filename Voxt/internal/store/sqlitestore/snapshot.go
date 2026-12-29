package sqlitestore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"time"

	"github.com/ebitengine/purego"
	"github.com/egoist/mygo/plugins/sqlite"
)

// backupLibrary is the SQLite that copies a database. iOS has no bundled one:
// the app links the system's.
func backupLibrary(goos string) (string, error) {
	if goos == "ios" {
		return "/usr/lib/libsqlite3.dylib", nil
	}
	return sqlite.LibraryPath()
}

// BackupFile takes a consistent snapshot, including committed WAL pages, at a new path.
// The plugin does not expose its handle. Use two private connections to its SQLite library.
func BackupFile(ctx context.Context, src, dst string) (err error) {
	const (
		readOnly     = 0x01
		readWrite    = 0x02
		fullMutex    = 0x10000
		sqliteBusy   = 5
		sqliteLocked = 6
		sqliteDone   = 101
	)
	if err = ctx.Err(); err != nil {
		return err
	}
	if err = sqlite.Load(); err != nil {
		return err
	}
	path, err := backupLibrary(runtime.GOOS)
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
	for name, fn := range map[string]any{
		"sqlite3_open_v2":       &open,
		"sqlite3_close_v2":      &closeDB,
		"sqlite3_backup_init":   &initCopy,
		"sqlite3_backup_step":   &step,
		"sqlite3_backup_finish": &finish,
	} {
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
	}{{&in, src, readOnly}, {&out, dst, readWrite}} {
		rc := open(item.file, item.db, item.flags|fullMutex, 0)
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
			return errors.New("SQLite backup timed out")
		default:
		}
		switch rc := step(copyHandle, 256); rc {
		case sqliteDone:
			return nil
		case 0:
			continue
		case sqliteBusy, sqliteLocked:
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

// PrepareReplacement checkpoints a private snapshot or a closed library.
// A busy WAL must never attach to a replacement database.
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
