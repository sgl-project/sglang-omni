package datadir

// Taking the library to another Mac: Settings → Storage exports the
// database (settings, history, meetings, dictionary, snippets) as one
// file, and imports one by replacing the database at the next start,
// while it is closed, keeping the replaced one beside it. Recordings
// and models stay on each Mac. API keys travel only by request.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// The same document as a settings transfer between Mac and iPhone.
const libraryKeys = "keys:portable"

// ImportOptions applies to one restore. Only the user's choice survives restart.
type ImportOptions struct {
	ImportKeys     bool                           `json:"importKeys,omitempty"`
	CheckProviders func(settings.Providers) error `json:"-"`
}

const (
	// ImportFile in the data folder asks the next start to swap in the
	// staged library (importedDB).
	ImportFile = "import.json"
	importedDB = "import.voxtlibrary"
	// BeforeImport is the replaced database, kept in the data folder.
	BeforeImport = sqlitestore.FileName + ".before-import"
	// exportedRoot stands for the data folder in an exported file: the
	// import rewrites it to the folder the file lands in.
	exportedRoot = "/voxt-exported-library"
)

// sqlite3 is macOS's: its .backup copies a consistent snapshot while the
// app keeps writing (the sqlite plugin refuses VACUUM INTO).
var sqlite3 = "/usr/bin/sqlite3"

// ExportLibrary writes the database of dataDir to dst as one file.
func ExportLibrary(ctx context.Context, dataDir, dst string, readKeys func(settings.Providers) (map[string]string, error)) error {
	tmp, err := os.MkdirTemp("", "voxt-export-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	snap := filepath.Join(tmp, "library.db")
	out, err := exec.CommandContext(ctx, sqlite3, filepath.Join(dataDir, sqlitestore.FileName), ".backup '"+snap+"'").CombinedOutput()
	if err != nil {
		return fmt.Errorf("copying the library: %v: %s", err, bytes.TrimSpace(out))
	}
	if _, err := sqlitestore.RewritePaths(ctx, snap, dataDir, exportedRoot); err != nil {
		return err
	}
	if err := sqlitestore.EditLibraryDocuments(ctx, snap, func(docs store.Documents) error {
		// An older app may have restored a file with a transfer document.
		if err := docs.Delete(ctx, libraryKeys); err != nil || readKeys == nil {
			return err
		}
		set, err := settings.Open(ctx, docs, nil)
		if err != nil {
			return err
		}
		keys, err := readKeys(set.Get().Providers)
		if err != nil || len(keys) == 0 {
			return err
		}
		raw, err := json.Marshal(keys)
		if err != nil {
			return err
		}
		return docs.Put(ctx, libraryKeys, raw)
	}); err != nil {
		return err
	}
	if _, err := sqlitestore.CheckFile(ctx, snap); err != nil {
		return err
	}
	return publishLibrary(snap, dst)
}

// A partial file must never replace an earlier backup or inherit its permissions.
func publishLibrary(src, dst string) error {
	f, err := os.CreateTemp(filepath.Dir(dst), ".voxt-library-*")
	if err != nil {
		return err
	}
	name := f.Name()
	defer os.Remove(name)
	if err := f.Close(); err != nil {
		return err
	}
	if _, err := copyVerified(src, name); err != nil {
		return err
	}
	return os.Rename(name, dst)
}

// StageImport checks the library file src and leaves a copy in dataDir
// for the next start to swap in.
func StageImport(ctx context.Context, dataDir, src string, options ImportOptions) error {
	staged := filepath.Join(dataDir, importedDB)
	if err := publishLibrary(src, staged); err != nil {
		return err
	}
	v, err := sqlitestore.CheckFile(ctx, staged)
	if err == nil && (v < 1 || v > sqlitestore.Version()) {
		err = fmt.Errorf("not a Voxt library this version can read (schema %d, this Voxt reads 1 to %d)", v, sqlitestore.Version())
	}
	if err == nil {
		err = sqlitestore.EditLibraryDocuments(ctx, staged, func(docs store.Documents) error {
			if options.CheckProviders != nil {
				set, err := settings.Open(ctx, docs, nil)
				if err != nil {
					return err
				}
				if err := options.CheckProviders(set.Get().Providers); err != nil {
					return err
				}
			}
			if !options.ImportKeys {
				return docs.Delete(ctx, libraryKeys)
			}
			_, err := readLibraryKeys(ctx, docs)
			return err
		})
	}
	if err == nil {
		err = WriteJSON(filepath.Join(dataDir, ImportFile), options)
	}
	if err != nil {
		removeDB(staged)
		return err
	}
	return nil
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

// finishImport swaps the staged library in for dir's database, keeping
// the database it replaces as BeforeImport. Any failure keeps the
// current database.
func finishImport(ctx context.Context, dir string) map[string]string {
	var pending ImportOptions
	approved := readJSON(filepath.Join(dir, ImportFile), &pending) && pending.ImportKeys
	os.Remove(filepath.Join(dir, ImportFile))
	staged := filepath.Join(dir, importedDB)
	defer removeDB(staged)
	fail := func(err error) {
		log.Printf("data folder: the library import failed, keeping the current one: %v", err)
	}
	var keys map[string]string
	err := sqlitestore.EditLibraryDocuments(ctx, staged, func(docs store.Documents) error {
		if approved {
			var err error
			keys, err = readLibraryKeys(ctx, docs)
			if err != nil {
				return err
			}
		}
		return docs.Delete(ctx, libraryKeys)
	})
	if err != nil {
		fail(err)
		return nil
	}
	if _, err := sqlitestore.RewritePaths(ctx, staged, exportedRoot, dir); err != nil {
		fail(err)
		return nil
	}
	if _, err := sqlitestore.CheckFile(ctx, staged); err != nil {
		fail(err)
		return nil
	}
	db, before := filepath.Join(dir, sqlitestore.FileName), filepath.Join(dir, BeforeImport)
	removeDB(before)
	if err := renameDB(db, before); err != nil {
		renameDB(before, db)
		fail(err)
		return nil
	}
	if err := renameDB(staged, db); err != nil {
		removeDB(db)
		renameDB(before, db)
		fail(err)
		return nil
	}
	log.Printf("data folder: imported a library into %s, the replaced one is %s", dir, before)
	return keys
}

// renameDB moves a closed database with its write-ahead log; a missing
// log is fine.
func renameDB(from, to string) error {
	os.Remove(from + "-shm")
	if err := os.Rename(from+"-wal", to+"-wal"); err != nil && !os.IsNotExist(err) {
		return err
	}
	return os.Rename(from, to)
}

func removeDB(path string) {
	for _, suffix := range []string{"", "-wal", "-shm"} {
		os.Remove(path + suffix)
	}
}
