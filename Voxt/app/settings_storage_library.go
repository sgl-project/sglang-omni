package main

// Settings → Storage → Another Mac: one file with the settings, history,
// meetings, dictionary and snippets (internal/datadir/library.go), and
// importing only its settings, dictionary and snippets (portable.go), which
// is also how the iPhone's settings come in.

import (
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

var chooseLibraryFile = func(a *app, then func(string)) {
	go func() {
		files, err := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: a.win, Title: i18n.T("Import library"),
			Filters: []mygo.FileFilter{{Name: i18n.T("Voxt library"), Extensions: []string{"voxtlibrary"}}}})
		if err != nil || len(files) == 0 {
			return
		}
		a.post(func() { then(files[0]) })
	}()
}

func (a *app) exportLibrary() {
	name := "Voxt-" + time.Now().Format("2006-01-02") + ".voxtlibrary"
	chooseExportFile(a, i18n.T("Export library"), name, func(dst string) {
		dir := a.dataDir()
		a.async(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			err := datadir.ExportLibrary(ctx, dir, dst)
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not export: %v", err))
					return
				}
				a.toast(i18n.T("Exported the library to %s", filepath.Base(dst)))
			})
		})
	})
}

func (a *app) importLibrary() {
	chooseLibraryFile(a, func(src string) {
		dir := a.dataDir()
		a.async(func() {
			err := datadir.StageImport(context.Background(), dir, src)
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not import: %v", err))
					return
				}
				appRelaunch() // the start swaps the library in (datadir.Resolve)
			})
		})
	})
}

// importSettings merges the portable settings, terms and snippets of a
// library file (another Mac's export, or the iPhone's) into this Mac's;
// its history, meetings and other settings stay.
func (a *app) importSettings() {
	chooseLibraryFile(a, func(src string) {
		repo, kr := a.lib.store.Dictionary(), a.keys
		a.async(func() {
			ctx := context.Background()
			lib, err := datadir.ReadPortable(ctx, src)
			terms := 0
			var keys []string
			var keyErr error
			if err == nil {
				terms, err = mergeLibraryTerms(ctx, repo, lib.Terms)
			}
			if err == nil { // a key the Keychain refuses does not stop the rest
				keys, keyErr = importKeys(kr, lib.Keys)
			}
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not import: %v", err))
					return
				}
				a.updateSettings(lib.Settings.Apply)
				snippets := 0
				if a.snip.loaded && len(lib.Snippets) > 0 {
					n := time.Now().UnixNano()
					list, added, updated := snippet.Merge(a.snip.list, lib.Snippets, func() string {
						n++
						return strconv.FormatInt(n, 36)
					})
					if added+updated > 0 {
						a.snip.list, snippets = list, added+updated
						a.saveSnippets()
					}
				}
				a.toast(i18n.T("Imported the settings: %d terms and %d snippets new or updated.", terms, snippets))
				if len(keys) > 0 {
					a.loadKeyMasks(keys)
					a.toast(i18n.T("Added %d API keys from the file. Delete the file now: it holds them in plain text.", len(keys)))
				}
				if keyErr != nil {
					a.toast(i18n.T("Could not save an API key in the Keychain: %v", keyErr))
				}
			})
		})
	})
}

// mergeLibraryTerms merges another library's terms as new ones of this
// dictionary's active profile: its ids and profiles mean nothing here.
func mergeLibraryTerms(ctx context.Context, repo store.Dictionary, in []store.Term) (int, error) {
	terms := make([]store.Term, 0, len(in))
	for _, t := range in {
		terms = append(terms, store.Term{Term: t.Term, Aliases: t.Aliases, Note: t.Note, Enabled: t.Enabled})
	}
	added, updated, err := mergeImported(ctx, repo, terms)
	return added + updated, err
}

// exportSettings writes this Mac's portable settings, terms and snippets
// as a library file without history or meetings: what the iPhone imports.
// With withKeys it also writes the remote services' API keys.
func (a *app) exportSettings(withKeys bool) {
	name := "Voxt-settings-" + time.Now().Format("2006-01-02") + ".voxtlibrary"
	chooseExportFile(a, i18n.T("Export settings"), name, func(dst string) {
		lib := datadir.PortableLibrary{Settings: settings.PortableOf(a.prefs), Snippets: slices.Clone(a.snip.list.Snippets)}
		repo, kr, prefs := a.lib.store.Dictionary(), a.keys, a.prefs
		a.async(func() {
			ctx := context.Background()
			if withKeys {
				lib.Keys = portableKeys(kr, prefs)
			}
			terms, err := repo.List(ctx, "")
			if err == nil {
				lib.Terms, err = terms, datadir.WritePortable(ctx, lib, dst)
			}
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not export: %v", err))
					return
				}
				a.toast(i18n.T("Exported the settings to %s", filepath.Base(dst)))
			})
		})
	})
}

// portableKeys is the API keys of the remote services p sets up, by
// Keychain account; a service without one is left out.
func portableKeys(kr keyring, p settings.Settings) map[string]string {
	keys := map[string]string{}
	add := func(kind local.Kind, list []settings.Provider) {
		for _, pr := range list {
			acct := providers.Account(kind, pr.ID)
			if v, err := kr.Get(acct); err == nil && v != "" {
				keys[acct] = v
			}
		}
	}
	add(local.LLM, p.Providers.LLM)
	add(local.ASR, p.Providers.ASR)
	return keys
}

// importKeys saves the file's API keys this Mac has none for: a key set
// here stays. It returns the accounts it saved.
func importKeys(kr keyring, in map[string]string) ([]string, error) {
	var added []string
	for _, acct := range slices.Sorted(maps.Keys(in)) {
		if have, err := kr.Get(acct); err == nil && have != "" || in[acct] == "" {
			continue
		}
		kind, id, _ := strings.Cut(acct, ".")
		if err := kr.Set(acct, "Voxt "+lookupService(local.Kind(kind), id).name+" API key", in[acct]); err != nil {
			return added, fmt.Errorf("the API key for %s: %w", id, err)
		}
		added = append(added, acct)
	}
	return added, nil
}
