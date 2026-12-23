package datadir

// A library is a complete, unencrypted SQLite snapshot. Selective settings
// transfers use a different entry point and never replace this file.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// The portable document is shared with iOS. Never copy it into the live library.
const libraryKeys = "keys:portable"

// LibraryKeys pairs keys with the source services before local settings are
// preserved. Only the in-memory result of a successful import carries keys.
type LibraryKeys struct {
	Providers settings.Providers
	Values    map[string]string
}

const (
	ImportFile   = "import.json"
	importedDB   = "import.voxtlibrary"
	BeforeImport = sqlitestore.FileName + ".before-import"
	exportedRoot = "/voxt-exported-library"
)

var staging sync.Mutex

type importIntent struct {
	ImportKeys bool   `json:"importKeys,omitempty"`
	SHA256     []byte `json:"sha256"`
}

// ExportLibrary shares the same snapshot path as the command-line exporter.
func ExportLibrary(ctx context.Context, dataDir, dst string, readKeys func(settings.Providers) (map[string]string, error)) error {
	return exportSnapshot(ctx, filepath.Join(dataDir, sqlitestore.FileName), dst, readKeys)
}

// StageImport checks the library before arming a restart. Re-check its
// fingerprint and the current local settings at the actual swap.
func StageImport(ctx context.Context, dataDir, src string, importKeys bool) error {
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
	if importKeys {
		if err := sqlitestore.EditLibraryDocuments(ctx, candidate, func(docs store.Documents) error {
			_, err := readLibraryKeys(ctx, docs)
			return err
		}); err != nil {
			return err
		}
	} else if err := removeLibraryKeys(ctx, candidate, nil); err != nil {
		return err
	}
	// A settings file's API keys go to no database: they belong in the Keychain.
	if err := sqlitestore.EditLibraryDocuments(ctx, candidate, func(docs store.Documents) error {
		return docs.Delete(ctx, KeysKey)
	}); err != nil {
		return err
	}
	if err := standalone(ctx, candidate, nil); err != nil {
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
	if err := WriteJSON(intent, importIntent{SHA256: sum, ImportKeys: importKeys}); err != nil {
		removeDB(staged)
		return err
	}
	return nil
}

func finishImport(ctx context.Context, dir string) *LibraryKeys {
	staging.Lock()
	defer staging.Unlock()
	intent := filepath.Join(dir, ImportFile)
	staged := filepath.Join(dir, importedDB)
	var pending importIntent
	ok := readJSON(intent, &pending)
	if err := os.Remove(intent); err != nil {
		log.Printf("data folder: unable to consume library import: %v", err)
		return nil
	}
	defer removeDB(staged)
	if !ok || len(pending.SHA256) == 0 {
		log.Print("data folder: missing library confirmation, please choose the file again")
		return nil
	}
	var keys *LibraryKeys
	if pending.ImportKeys {
		keys = &LibraryKeys{}
	}
	if err := replaceLibrary(ctx, dir, staged, pending.SHA256, keys); err != nil {
		log.Printf("data folder: the library import failed, keeping the current one: %v", err)
		return nil
	}
	log.Printf("data folder: imported a library into %s, previous library kept as %s", dir, BeforeImport)
	return keys
}

func replaceLibrary(ctx context.Context, dir, staged string, want []byte, keys *LibraryKeys) error {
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
	if err := removeLibraryKeys(ctx, staged, keys); err != nil {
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
	if err := removeLibraryKeys(ctx, snap, nil); err != nil {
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
	// library replacement. Retain encrypted rollback history and its key reference.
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

func readLibraryKeys(ctx context.Context, docs store.Documents) (map[string]string, error) {
	raw, ok, err := docs.Get(ctx, libraryKeys)
	if err != nil || !ok {
		return nil, err
	}
	var keys map[string]string
	if json.Unmarshal(raw, &keys) != nil {
		return nil, errors.New("invalid library API keys")
	}
	return keys, nil
}

func removeLibraryKeys(ctx context.Context, path string, keys *LibraryKeys) error {
	if keys != nil {
		src, _, err := librarySettings(ctx, path)
		if err != nil {
			return err
		}
		keys.Providers = src.Providers
	}
	return sqlitestore.EditLibraryDocuments(ctx, path, func(docs store.Documents) error {
		if keys != nil {
			var err error
			keys.Values, err = readLibraryKeys(ctx, docs)
			if err != nil {
				return err
			}
		}
		return docs.Delete(ctx, libraryKeys)
	})
}
