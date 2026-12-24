package datadir

// Settings only, between devices: the iOS app and Settings → Storage →
// "Import settings" read a library file (ExportLibrary's, or WritePortable's
// from the iPhone) for its portable settings, dictionary and snippets, and
// merge them in; the device's history, meetings and other settings stay.

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// PortableLibrary is what a settings-only import takes from a library.
type PortableLibrary struct {
	Settings settings.Portable
	Terms    []store.Term // the active dictionary profile's
	Snippets []snippet.Snippet
	// Keys are API keys by Keychain account ("llm.openai"), only when the
	// user ticked "Include API keys" on export: in plain text in the file.
	Keys map[string]string
}

// KeysKey is the document a settings file keeps its API keys in, if any.
// Only WritePortable writes it; a whole-library export never has one, and
// StageImport drops it unless the user asked to add the keys.
const KeysKey = "keys:portable"

// ReadPortable reads src, a library file, on a copy: opening a database
// writes beside it, and src may be in a folder the app may only read.
func ReadPortable(ctx context.Context, src string) (PortableLibrary, error) {
	dir, err := os.MkdirTemp("", "voxt-read-")
	if err != nil {
		return PortableLibrary{}, err
	}
	defer os.RemoveAll(dir)
	db := filepath.Join(dir, sqlitestore.FileName)
	if _, err := copyVerified(src, db); err != nil {
		return PortableLibrary{}, err
	}
	v, err := sqlitestore.CheckFile(ctx, db)
	if err != nil || v < 1 || v > sqlitestore.Version() {
		if v > sqlitestore.Version() || isForwardCompatibleSchemaError(err) {
			return readPortableFallback(ctx, db)
		}
		if err == nil {
			err = fmt.Errorf("not a Voxt library this version can read (schema %d, this Voxt reads 1 to %d)", v, sqlitestore.Version())
		}
		return PortableLibrary{}, err
	}
	s, err := sqlitestore.Open(ctx, dir)
	if err != nil {
		return PortableLibrary{}, err
	}
	defer s.Close()
	rawSettings, hasSettings, err := s.Documents().Get(ctx, settings.Key)
	if err != nil {
		return PortableLibrary{}, err
	}
	var out PortableLibrary
	if hasSettings {
		out.Settings, err = decodePortableSettings(rawSettings)
		if err != nil {
			return PortableLibrary{}, err
		}
	} else {
		out.Settings = settings.PortableOf(settings.Defaults())
	}
	if out.Terms, err = s.Dictionary().List(ctx, ""); err != nil {
		return PortableLibrary{}, err
	}
	raw, ok, err := s.Documents().Get(ctx, snippet.Key)
	if err != nil {
		return PortableLibrary{}, err
	}
	if ok {
		var l snippet.List
		if err := json.Unmarshal(raw, &l); err != nil {
			return PortableLibrary{}, fmt.Errorf("the library's snippets: %w", err)
		}
		out.Snippets = l.Snippets
	}
	raw, ok, err = s.Documents().Get(ctx, KeysKey)
	if err != nil {
		return PortableLibrary{}, err
	}
	if ok {
		if err := json.Unmarshal(raw, &out.Keys); err != nil {
			return PortableLibrary{}, fmt.Errorf("the library's API keys: %w", err)
		}
	}
	return out, nil
}

func isForwardCompatibleSchemaError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "unsupported voxt database version") ||
		strings.Contains(msg, "unexpected tables or triggers") ||
		strings.Contains(msg, "unexpected voxt schema")
}

func readPortableFallback(ctx context.Context, db string) (PortableLibrary, error) {
	_, docs, terms, err := sqlitestore.ReadPortableRaw(ctx, db, []string{settings.Key, snippet.Key, KeysKey})
	if err != nil {
		return PortableLibrary{}, err
	}
	out := PortableLibrary{
		Settings: settings.PortableOf(settings.Defaults()),
		Terms:    terms,
	}
	if rawSettings, ok := docs[settings.Key]; ok {
		out.Settings, err = decodePortableSettings(rawSettings)
		if err != nil {
			return PortableLibrary{}, err
		}
	}
	if rawSnippets, ok := docs[snippet.Key]; ok {
		var l snippet.List
		if err := json.Unmarshal(rawSnippets, &l); err != nil {
			return PortableLibrary{}, fmt.Errorf("the library's snippets: %w", err)
		}
		out.Snippets = l.Snippets
	}
	if rawKeys, ok := docs[KeysKey]; ok {
		if err := json.Unmarshal(rawKeys, &out.Keys); err != nil {
			return PortableLibrary{}, fmt.Errorf("the library's API keys: %w", err)
		}
	}
	return out, nil
}

func decodePortableSettings(raw []byte) (settings.Portable, error) {
	if s, err := settings.Migrate(raw); err == nil {
		return settings.PortableOf(s), nil
	}
	p, err := settings.PortableFromRawJSON(raw)
	if err != nil {
		return settings.Portable{}, fmt.Errorf("settings: %w", err)
	}
	return p, nil
}

// WritePortable writes lib as a library file at dst: a new library with
// default settings but lib's portable ones, its terms and its snippets.
// It needs no sqlite3 command, so the iOS app can write one too.
func WritePortable(ctx context.Context, lib PortableLibrary, dst string) error {
	dir, err := os.MkdirTemp("", "voxt-write-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	s, err := sqlitestore.Open(ctx, dir)
	if err != nil {
		return err
	}
	err = fillPortable(ctx, s, lib)
	if cerr := s.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	db := filepath.Join(dir, sqlitestore.FileName)
	if _, err := sqlitestore.CheckFile(ctx, db); err != nil {
		return err
	}
	_, err = copyVerified(db, dst)
	return err
}

func fillPortable(ctx context.Context, s *sqlitestore.Store, lib PortableLibrary) error {
	set, err := settings.Open(ctx, s.Documents(), nil)
	if err != nil {
		return err
	}
	if err := set.Update(ctx, lib.Settings.Apply); err != nil {
		return err
	}
	now := time.Now()
	for i, t := range lib.Terms {
		if t.ID == "" { // the iPhone's terms have none
			t.ID = core.NewID(now.Add(time.Duration(i)))
		}
		if t.CreatedAt.IsZero() {
			t.CreatedAt = now.Add(time.Duration(i))
		}
		if t.UpdatedAt.IsZero() {
			// Preserve input priority order (index 0 = highest priority / most recent)
			// so Mac's dict.Hints (UpdatedAt DESC) and iOS agree on top-N keyterms.
			t.UpdatedAt = now.Add(-time.Duration(i) * time.Millisecond)
		}
		if err := s.Dictionary().Put(ctx, t); err != nil {
			return fmt.Errorf("term %q: %w", t.Term, err)
		}
	}
	if len(lib.Snippets) > 0 {
		list := slices.Clone(lib.Snippets)
		for i := range list {
			if list[i].ID == "" { // the iPhone's snippets have none; the Snippets page edits and deletes by id
				list[i].ID = core.NewID(now.Add(time.Duration(i)))
			}
		}
		if err := putJSON(ctx, s, snippet.Key, snippet.List{Snippets: list}); err != nil {
			return err
		}
	}
	if len(lib.Keys) > 0 {
		return putJSON(ctx, s, KeysKey, lib.Keys)
	}
	return nil
}

func putJSON(ctx context.Context, s *sqlitestore.Store, key string, v any) error {
	doc, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return s.Documents().Put(ctx, key, doc)
}
