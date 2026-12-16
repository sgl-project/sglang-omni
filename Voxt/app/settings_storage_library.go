package main

// Settings → Storage → Another Mac: one file with the settings, history,
// meetings, dictionary and snippets (internal/datadir/library.go).

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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

func (a *app) exportLibrary(withKeys bool) {
	name := "Voxt-" + time.Now().Format("2006-01-02") + ".voxtlibrary"
	chooseExportFile(a, i18n.T("Export library"), name, func(dst string) {
		dir, ring := a.dataDir(), a.keys
		a.async(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			var readKeys func(settings.Providers) (map[string]string, error)
			if withKeys {
				readKeys = func(p settings.Providers) (map[string]string, error) { return readLibraryAPIKeys(ring, p) }
			}
			err := datadir.ExportLibrary(ctx, dir, dst, readKeys)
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

func (a *app) importLibrary(withKeys bool) {
	chooseLibraryFile(a, func(src string) {
		dir, ring, current := a.dataDir(), a.keys, a.prefs.Providers
		a.async(func() {
			err := datadir.StageImport(context.Background(), dir, src, datadir.ImportOptions{
				ImportKeys: withKeys,
				CheckProviders: func(incoming settings.Providers) error {
					return checkLibraryEndpoints(ring, current, incoming)
				},
			})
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

type libraryService struct {
	name, endpoint string
}

// Only configured API services can participate. In particular, a ChatGPT
// sign-in shares the language model namespace but is never an API key.
func libraryAccounts(p settings.Providers) map[string]libraryService {
	accounts := make(map[string]libraryService)
	// Match the first setup used by providers.Setup and providers.SpeechSetup.
	add := func(account, name, endpoint string) {
		if _, exists := accounts[account]; !exists {
			accounts[account] = libraryService{name, endpoint}
		}
	}
	for _, model := range p.LLM {
		if preset, ok := llm.LookupPreset(model.ID); ok && !preset.SignIn {
			add(providers.Account(local.LLM, model.ID), preset.Name, model.Endpoint)
		}
	}
	for _, speech := range p.ASR {
		if preset, ok := providers.LookupSpeech(speech.ID); ok {
			add(providers.Account(local.ASR, speech.ID), preset.Name, speech.Endpoint)
		}
	}
	return accounts
}

func readLibraryAPIKeys(ring keyring, p settings.Providers) (map[string]string, error) {
	keys := make(map[string]string)
	for account := range libraryAccounts(p) {
		value, err := ring.Get(account)
		if err != nil {
			return nil, errors.New(i18n.T("Could not read API keys from the Keychain."))
		}
		if value != "" {
			keys[account] = value
		}
	}
	return keys, nil
}

// A full restore must not redirect a key already on this Mac.
func checkLibraryEndpoints(ring keyring, current, incoming settings.Providers) error {
	existing := libraryAccounts(current)
	for account, service := range libraryAccounts(incoming) {
		if existing[account].endpoint == service.endpoint {
			continue
		}
		if value, err := ring.Get(account); err != nil || value != "" {
			return errors.New(i18n.T("The file changes the address for %s. Check this Mac's API key and service address before importing.", service.name))
		}
	}
	return nil
}

func (a *app) importLibraryKeys(keys map[string]string) {
	ring, configured := a.keys, a.prefs.Providers
	a.async(func() {
		added, failed := restoreLibraryKeys(ring, configured, keys)
		clear(keys)
		a.post(func() {
			a.loadKeyMasks(added)
			if failed {
				a.toast(i18n.T("Library imported. Some API keys could not be saved to the Keychain."))
				return
			}
			a.toast(i18n.T("Library imported. Delete the file because it contains API keys in plain text."))
		})
	})
}

// A Keychain error never means the account is empty.
func restoreLibraryKeys(ring keyring, p settings.Providers, keys map[string]string) (added []string, failed bool) {
	for account, service := range libraryAccounts(p) {
		value := strings.TrimSpace(keys[account])
		if value == "" {
			continue
		}
		have, err := ring.Get(account)
		if err != nil {
			failed = true
			continue
		}
		if have != "" {
			continue
		}
		if err := ring.Set(account, "Voxt "+service.name+" API key", value); err != nil {
			failed = true
			continue
		}
		added = append(added, account)
	}
	return added, failed
}
