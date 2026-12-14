package main

// Settings → Storage → Another Mac: one file with the settings, history,
// meetings, dictionary and snippets (internal/datadir/library.go), and
// importing only its settings, dictionary and snippets (portable.go), which
// is also how the iPhone's settings come in.

import (
	"cmp"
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
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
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

// importSettings reads a library file (another Mac's export, or the
// iPhone's) and asks before confirmSettingsImport merges it.
func (a *app) importSettings() {
	kr := a.keys
	chooseLibraryFile(a, func(src string) {
		a.async(func() {
			lib, err := datadir.ReadPortable(context.Background(), src)
			keyed := map[string]bool{}
			for kind, list := range map[local.Kind][]settings.Provider{local.LLM: lib.Settings.LLM, local.ASR: lib.Settings.ASR} {
				for _, p := range list {
					// A key the Keychain would not read counts as there: the service keeps its address.
					if v, err := kr.Get(providers.Account(kind, p.ID)); err != nil || v != "" {
						keyed[providers.Account(kind, p.ID)] = true
					}
				}
			}
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not import: %v", err))
					return
				}
				a.settingsFile, a.settingsKeyed = &lib, keyed
			})
		})
	})
}

// settingsImportText says what importing lib into s changes: the
// services it sets up, each with the address it will use (keyed: the
// accounts that hold a key here, as confirmSettingsImport applies it).
func settingsImportText(lib *datadir.PortableLibrary, s settings.Settings, keyed map[string]bool) string {
	if lib == nil {
		return ""
	}
	s.Providers.LLM, s.Providers.ASR = slices.Clone(s.Providers.LLM), slices.Clone(s.Providers.ASR)
	lib.Settings.ApplyKeys(&s, func(acct string) bool { return keyed[acct] })
	lines := []string{i18n.T("These settings replace this Mac's languages and prompts, and set up the services below; dictionary terms and snippets are added.")}
	line := func(name string, list []settings.Provider, id string) {
		at := ""
		if i := slices.IndexFunc(list, func(p settings.Provider) bool { return p.ID == id }); i >= 0 {
			at = list[i].Endpoint
		}
		if at == "" {
			at = i18n.T("its usual address")
		}
		lines = append(lines, i18n.T("%s, at %s", name, at))
	}
	for _, p := range lib.Settings.LLM {
		line(uitext.PresetName(p.ID), s.Providers.LLM, p.ID)
	}
	for _, p := range lib.Settings.ASR {
		line(uitext.SpeechName(p.ID), s.Providers.ASR, p.ID)
	}
	if len(lib.Keys) > 0 {
		lines = append(lines, i18n.T("The file holds API keys; only those this Mac has not got are saved."))
	}
	return strings.Join(lines, "\n")
}

// confirmSettingsImport merges the waiting file's portable settings,
// terms and snippets into this Mac's when yes; history, meetings and
// other settings stay.
func (a *app) confirmSettingsImport(yes bool) {
	file, keyed := a.settingsFile, a.settingsKeyed
	a.settingsFile, a.settingsKeyed = nil, nil
	if !yes || file == nil {
		return
	}
	lib := *file
	repo, docs, kr := a.lib.store.Dictionary(), a.lib.store.Documents(), a.keys
	loaded := a.snip.loaded
	a.async(func() {
		ctx := context.Background()
		var stored snippet.List
		var err error
		if !loaded {
			stored, err = readSnippets(ctx, docs)
		}
		terms := 0
		var keys []string
		var keyErr error
		if err == nil {
			terms, err = mergeLibraryTerms(ctx, repo, lib.Terms)
		}
		if err == nil { // a key the Keychain refuses does not stop the rest
			keys, keyErr = importKeys(kr, lib.Keys, lib.Settings)
		}
		a.post(func() {
			if err != nil {
				a.toast(i18n.T("Could not import: %v", err))
				return
			}
			a.updateSettings(func(s *settings.Settings) {
				lib.Settings.ApplyKeys(s, func(acct string) bool { return keyed[acct] })
			})
			if !a.snip.loaded { // the snippets page has not read them: take what the store held
				a.snip.list, a.snip.loaded = stored, true
			}
			snippets := 0
			if len(lib.Snippets) > 0 {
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
				msg := i18n.T("Added %d API keys from the file. Delete the file now: it holds them in plain text.", len(keys))
				if len(keys) == 1 {
					msg = i18n.T("Added 1 API key from the file. Delete the file now: it holds it in plain text.")
				}
				a.toast(msg)
			}
			if keyErr != nil {
				a.toast(i18n.T("Could not save an API key in the Keychain: %v", keyErr))
			}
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
		lib := datadir.PortableLibrary{Settings: settings.PortableOf(a.prefs)}
		loaded, list := a.snip.loaded, slices.Clone(a.snip.list.Snippets) // the page's list holds edits not yet saved
		repo, docs, kr, prefs := a.lib.store.Dictionary(), a.lib.store.Documents(), a.keys, a.prefs
		a.async(func() {
			ctx := context.Background()
			if withKeys {
				lib.Keys = portableKeys(kr, prefs)
			}
			var err error
			lib.Snippets = list
			if !loaded {
				var l snippet.List
				l, err = readSnippets(ctx, docs)
				lib.Snippets = l.Snippets
			}
			if err == nil {
				lib.Terms, err = repo.List(ctx, "")
			}
			if err == nil {
				err = datadir.WritePortable(ctx, lib, dst)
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

// importKeys saves the file's API keys this Mac has none for, for the
// services p sets up: a key set here stays, and an account for anything
// else is ignored; a key the Keychain would not read is left as it is,
// and the first such error is returned. It returns the accounts it saved.
func importKeys(kr keyring, in map[string]string, p settings.Portable) ([]string, error) {
	var added []string
	var readErr error
	for _, acct := range slices.Sorted(maps.Keys(in)) {
		known := slices.ContainsFunc(p.LLM, func(pr settings.Provider) bool { return providers.Account(local.LLM, pr.ID) == acct }) ||
			slices.ContainsFunc(p.ASR, func(pr settings.Provider) bool { return providers.Account(local.ASR, pr.ID) == acct })
		if !known || in[acct] == "" {
			continue
		}
		kind, id, _ := strings.Cut(acct, ".")
		have, err := kr.Get(acct)
		if err != nil { // not known to be missing: this Mac's key may be there, so leave it
			readErr = cmp.Or(readErr, fmt.Errorf("the API key for %s: %w", id, err))
			continue
		}
		if have != "" {
			continue
		}
		if err := kr.Set(acct, "Voxt "+lookupService(local.Kind(kind), id).name+" API key", in[acct]); err != nil {
			return added, fmt.Errorf("the API key for %s: %w", id, err)
		}
		added = append(added, acct)
	}
	return added, readErr
}
