package datadir

// A library is a complete, unencrypted SQLite snapshot. Selective settings
// transfers use a different entry point and never replace this file.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

const (
	ImportFile   = "import.json"
	importedDB   = "import.voxtlibrary"
	BeforeImport = sqlitestore.FileName + ".before-import"
	exportedRoot = "/voxt-exported-library"
)

var staging sync.Mutex

type importIntent struct {
	SHA256 []byte `json:"sha256"`
}

// ExportLibrary takes a consistent snapshot even when another reader
// pins WAL pages. The destination is replaced only after verification.
func ExportLibrary(ctx context.Context, dataDir, dst string) error {
	db := filepath.Join(dataDir, sqlitestore.FileName)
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

// StageImport checks the library before arming a restart. Re-check its
// fingerprint and the current local settings at the actual swap.
func StageImport(ctx context.Context, dataDir, src string) error {
	staging.Lock()
	defer staging.Unlock()
	intent := filepath.Join(dataDir, ImportFile)
	if _, err := os.Lstat(intent); err == nil {
		return errors.New("a library is already staged for import")
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	tmp, err := os.MkdirTemp(dataDir, ".voxt-stage-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	candidate := filepath.Join(tmp, importedDB)
	if err := checkedLibraryCopy(ctx, src, candidate); err != nil {
		return err
	}
	if _, _, err := librarySettings(ctx, candidate); err != nil {
		return err
	}
	sum, err := fileHash(candidate)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	staged := filepath.Join(dataDir, importedDB)
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if err := os.Remove(staged + suffix); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if err := os.Rename(candidate, staged); err != nil {
		return err
	}
	if err := WriteJSON(intent, importIntent{sum}); err != nil {
		removeDB(staged)
		return err
	}
	return nil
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

func finishImport(ctx context.Context, dir string) {
	staging.Lock()
	defer staging.Unlock()
	intent := filepath.Join(dir, ImportFile)
	staged := filepath.Join(dir, importedDB)
	var pending importIntent
	ok := readJSON(intent, &pending)
	if err := os.Remove(intent); err != nil {
		log.Printf("data folder: unable to consume library import: %v", err)
		return
	}
	defer removeDB(staged)
	if !ok || len(pending.SHA256) == 0 {
		log.Print("data folder: missing library confirmation, please choose the file again")
		return
	}
	if err := replaceLibrary(ctx, dir, staged, pending.SHA256); err != nil {
		log.Printf("data folder: the library import failed, keeping the current one: %v", err)
		return
	}
	log.Printf("data folder: imported a library into %s, previous library kept as %s", dir, BeforeImport)
}

func replaceLibrary(ctx context.Context, dir, staged string, want []byte) error {
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if _, err := os.Lstat(staged + suffix); !errors.Is(err, os.ErrNotExist) {
			return errors.New("unexpected staged library sidecar")
		}
	}
	sum, err := fileHash(staged)
	if err != nil {
		return err
	}
	if !bytes.Equal(want, sum) {
		return errors.New("staged library changed")
	}
	if _, err := sqlitestore.CheckFile(ctx, staged); err != nil {
		return err
	}
	if _, err := sqlitestore.RewritePaths(ctx, staged, exportedRoot, dir); err != nil {
		return err
	}
	db := filepath.Join(dir, sqlitestore.FileName)
	protected, err := protectedSettings(ctx, db, staged)
	if err != nil {
		return err
	}
	if err := standalone(ctx, staged, protected); err != nil {
		return err
	}
	if _, err := sqlitestore.CheckFile(ctx, staged); err != nil {
		return err
	}
	// A read-only integrity check may have recreated an empty WAL.
	if err := standalone(ctx, staged, nil); err != nil {
		return err
	}
	if err := standalone(ctx, db, nil); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(dir, ".voxt-preserve-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	snap := filepath.Join(tmp, "original")
	if err := sqlitestore.BackupFile(ctx, db, snap); err != nil {
		return err
	}
	if _, err := sqlitestore.CheckFile(ctx, snap); err != nil {
		return err
	}
	if err := standalone(ctx, snap, nil); err != nil {
		return err
	}
	if err := standalone(ctx, db, nil); err != nil {
		return err
	}
	before := filepath.Join(dir, BeforeImport)
	stamp := time.Now().UTC().Format("20060102T150405.000000000Z")
	if old, err := os.Lstat(before); err == nil {
		if !old.Mode().IsRegular() {
			return errors.New("invalid previous backup path")
		}
		if err := standalone(ctx, before, nil); err != nil {
			return err
		}
		if err := os.Rename(before, before+"."+stamp); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(snap, before); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// Never let an old sync identity publish a mass deletion after a
	// library replacement. Retain encrypted rollback history with its key.
	state := filepath.Join(dir, ".voxt-sync")
	archived := before + "." + stamp + ".sync"
	moved := false
	if err := os.Rename(state, archived); err == nil {
		moved = true
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("pause settings sync: %w", err)
	}
	if err := os.Rename(staged, db); err != nil {
		if moved {
			return errors.Join(err, os.Rename(archived, state))
		}
		return err
	}
	return nil
}

func removeDB(path string) {
	for _, suffix := range []string{"", "-wal", "-shm", "-journal"} {
		os.Remove(path + suffix)
	}
}
