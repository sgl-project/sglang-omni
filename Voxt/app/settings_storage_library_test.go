package main

import (
	"bytes"
	"context"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// Settings → Storage: Export… writes the library to the chosen file;
// Import… asks first, then stages the chosen file and restarts.
func TestStorageLibraryExportImport(t *testing.T) {
	source := &memKeys{m: map[string]string{
		"llm.openai": "example-model-secret", "asr.openai": "example-speech-secret",
		"llm.codex": "example-login-secret", "llm.deepseek": "example-unused-secret",
	}}
	useKeys(t, source)
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.General.MainLanguage = "zh"
		s.Providers.LLM = []settings.Provider{{ID: "openai"}, {ID: "codex"}, {ID: "custom-2"}}
		s.Providers.ASR = []settings.Provider{{ID: "openai"}}
	})
	if err := a.lib.store.Dictionary().Put(context.Background(), store.Term{ID: "round-trip-term", Term: "RoundTrip", Enabled: true}); err != nil {
		t.Fatal(err)
	}
	if err := a.lib.store.History().Put(context.Background(), store.Entry{ID: "round-trip-history", Kind: store.KindTranscribe, CreatedAt: time.Now(), Result: "round trip"}); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "Voxt.voxtlibrary")
	oldSave, oldOpen, oldRelaunch := chooseExportFile, chooseLibraryFile, appRelaunch
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
	relaunched := false
	appRelaunch = func() { relaunched = true }
	defer func() { chooseExportFile, chooseLibraryFile, appRelaunch = oldSave, oldOpen, oldRelaunch }()
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/storage")
	clickControl(t, tt, "Library")
	frames(tt)

	click(t, tt, "Export…")
	if hasPrefix(tt, "Anyone with this file") {
		t.Fatal("keys enabled by default")
	}
	click(t, tt, "Include API keys")
	if !hasPrefix(tt, "Anyone with this file") {
		t.Fatal("missing warning")
	}
	click(t, tt, "Cancel")
	if _, err := os.Stat(file); !os.IsNotExist(err) {
		t.Fatal("cancel wrote a file")
	}

	plain := file
	for _, withKeys := range []bool{false, true, false} {
		click(t, tt, "Export…")
		if hasPrefix(tt, "Anyone with this file") {
			t.Fatal("previous consent carried over")
		}
		if withKeys {
			file = filepath.Join(filepath.Dir(plain), "WithKeys.voxtlibrary")
			click(t, tt, "Include API keys")
		} else {
			file = plain
		}
		click(t, tt, "Choose location…")
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("no exported file: %v; toasts %q", err, a.toasts)
		}
		if bytes.Contains(raw, []byte("keys:portable")) != withKeys || bytes.Contains(raw, []byte("example-")) != withKeys {
			t.Fatalf("wrong export contents with keys selected = %t", withKeys)
		}
		// Windows keeps no mode bits: the file has the folder's security,
		// which is the user's alone in their own folders.
		if info, err := os.Stat(file); err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
			t.Fatal("library is not private")
		}
	}
	file = filepath.Join(filepath.Dir(plain), "WithKeys.voxtlibrary")
	if _, found, err := a.lib.store.Documents().Get(t.Context(), "keys:portable"); err != nil || found {
		t.Fatal("key document in source library")
	}
	b, _, tt := newTestApp(t)
	b.updateSettings(func(s *settings.Settings) {
		s.General.MainLanguage = "en"
		s.Providers.LLM = []settings.Provider{{ID: "openai", Endpoint: "https://example.org/v1"}}
		s.Providers.ASR = []settings.Provider{{ID: "openai"}}
	})
	tt.SetSize(windowWidth, 2400)
	b.navigate("/settings/storage")
	clickControl(t, tt, "Library")
	frames(tt)
	click(t, tt, "Import…")
	frames(tt)
	if relaunched {
		t.Fatal("restarted before the question")
	}
	click(t, tt, i18n.Platform("Add missing API keys to this Mac’s Keychain", "Add missing API keys to this PC’s Credential Manager"))
	click(t, tt, "Choose file…")
	if !relaunched {
		t.Fatalf("did not restart to import; toasts %q", b.toasts)
	}
	if intent, err := os.ReadFile(filepath.Join(b.dataDir(), datadir.ImportFile)); err != nil || bytes.Contains(intent, []byte("example-")) {
		t.Fatalf("missing import confirmation or plaintext keys in marker: %v", err)
	}

	dir := b.dataDir()
	b.lib.close()
	_, keys, err := datadir.ResolveWithLibraryKeys(dir)
	if err != nil || keys == nil || !maps.Equal(keys.Values, map[string]string{"llm.openai": "example-model-secret", "asr.openai": "example-speech-secret"}) {
		t.Fatalf("wrong keys after restart: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, sqlitestore.FileName))
	if err != nil || bytes.Contains(raw, []byte("example-")) {
		t.Fatal("API keys left in restored database")
	}
	target := &memKeys{m: map[string]string{"llm.openai": "keep-local"}}
	useKeys(t, target)
	restored, _, _ := newTestAppIn(t, dir)
	if restored.prefs.General.MainLanguage != "zh" {
		t.Fatal("the import did not restore the exported settings")
	}
	terms, err := restored.lib.store.Dictionary().List(context.Background(), "")
	if err != nil || len(terms) != 1 || terms[0].Term != "RoundTrip" {
		t.Fatalf("the import did not restore the dictionary: %v %+v", err, terms)
	}
	entry, err := restored.lib.store.History().Get(context.Background(), "round-trip-history")
	if err != nil || entry.Result != "round trip" {
		t.Fatalf("the import did not restore history: %v", err)
	}
	restored.keyMasks["llm.custom"] = "unrelated"
	keys.Values["llm.codex"], keys.Values["llm.deepseek"] = "not-a-key", "unconfigured"
	restored.importLibraryKeys(keys)
	if !strings.Contains(strings.Join(restored.toasts, " "), "skipped") {
		t.Fatal("no notice for unmatched services")
	}
	// The import adds missing services without redirecting a local one.
	if got := restored.prefs.Providers.LLM; len(got) != 3 || got[0].ID != "openai" || got[0].Endpoint != "https://example.org/v1" ||
		got[1].ID != "codex" || got[2].ID != "custom-2" {
		t.Fatalf("import did not merge services and keep the local address: %+v", got)
	}
	if len(keys.Values) != 0 || restored.keyMasks["asr.openai"] != maskKey("example-speech-secret") || restored.keyMasks["llm.custom"] != "unrelated" {
		t.Fatal("restart did not consume the transfer and refresh just the added key")
	}
	if !maps.Equal(target.m, map[string]string{"llm.openai": "keep-local", "asr.openai": "example-speech-secret"}) {
		t.Fatal("restore did not limit writes to missing configured API keys")
	}
}

func TestLibraryImportFreshMacRestoresProvidersAndKeys(t *testing.T) {
	providers := []settings.Provider{
		{ID: "deepseek", Endpoint: "https://api.deepseek.com/v1", Model: "deepseek-chat"},
		{ID: "custom-2", Endpoint: "https://models.example.org/v1", Model: "custom-model"},
	}
	source := &memKeys{m: map[string]string{
		"llm.deepseek": "example-deepseek-secret", "llm.custom-2": "example-custom-secret",
	}}
	useKeys(t, source)
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = providers
		s.Features.Transcribe.LLM = "deepseek"
		s.Features.Translate.LLM = "custom-2"
		s.Features.Rewrite.LLM = "deepseek"
	})
	file := filepath.Join(t.TempDir(), "Fresh.voxtlibrary")
	oldSave := chooseExportFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	t.Cleanup(func() { chooseExportFile = oldSave })
	a.exportLibrary(true)

	target := &memKeys{m: map[string]string{}}
	useKeys(t, target)
	b, _, _ := newTestApp(t)
	if len(b.prefs.Providers.LLM) != 0 || len(b.prefs.Providers.ASR) != 0 {
		t.Fatal("the fresh target was not empty")
	}
	dir := b.dataDir()
	b.lib.close()
	if err := datadir.StageImport(t.Context(), dir, file, true); err != nil {
		t.Fatal(err)
	}
	_, keys, err := datadir.ResolveWithLibraryKeys(dir)
	if err != nil || keys == nil {
		t.Fatalf("could not finish the fresh import: %v", err)
	}
	restored, _, _ := newTestAppIn(t, dir)
	restored.importLibraryKeys(keys)

	got := restored.prefs.Providers.LLM
	if len(got) != len(providers) {
		t.Fatalf("fresh import restored %d providers, want %d", len(got), len(providers))
	}
	for i, want := range providers {
		if got[i].ID != want.ID || got[i].Endpoint != want.Endpoint || got[i].Model != want.Model {
			t.Errorf("provider %d = (id %q, endpoint %q, model %q), want (id %q, endpoint %q, model %q)",
				i, got[i].ID, got[i].Endpoint, got[i].Model, want.ID, want.Endpoint, want.Model)
		}
	}
	if restored.prefs.Features.Transcribe.LLM != "deepseek" ||
		restored.prefs.Features.Translate.LLM != "custom-2" ||
		restored.prefs.Features.Rewrite.LLM != "deepseek" {
		t.Error("fresh import did not restore the features' selected services")
	}
	if !maps.Equal(target.m, source.m) {
		t.Error("fresh import did not restore exactly the exported keys")
	}
	if len(restored.keyMasks["llm.deepseek"]) == 0 || len(restored.keyMasks["llm.custom-2"]) == 0 {
		t.Error("fresh import did not refresh the restored key masks")
	}
	if _, found, err := restored.lib.store.Documents().Get(t.Context(), datadir.KeysKey); err != nil || found {
		t.Error("fresh import left keys:portable in the live library")
	}
}

type unreadableLibraryKeys struct{ *memKeys }

func (k unreadableLibraryKeys) Get(string) (string, error) {
	return "", errors.New("private keychain error")
}

func TestLibraryKeychainFailure(t *testing.T) {
	ring := unreadableLibraryKeys{&memKeys{m: map[string]string{"llm.openai": "original"}}}
	useKeys(t, ring.memKeys)
	a, _, _ := newTestApp(t)
	a.keys = ring
	a.updateSettings(func(s *settings.Settings) { s.Providers.LLM = []settings.Provider{{ID: "openai"}} })
	file := filepath.Join(t.TempDir(), "backup.voxtlibrary")
	if err := os.WriteFile(file, []byte("old backup"), 0644); err != nil {
		t.Fatal(err)
	}
	oldSave := chooseExportFile
	t.Cleanup(func() { chooseExportFile = oldSave })
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	a.exportLibrary(true)
	if raw, err := os.ReadFile(file); err != nil || string(raw) != "old backup" {
		t.Fatal("failed export overwrote backup")
	}
	if msg := strings.Join(a.toasts, " "); !strings.Contains(msg, "Could not read API keys") || strings.Contains(msg, "private keychain error") {
		t.Fatal("expected safe failure message")
	}
	a.exportLibrary(false)
	if raw, err := os.ReadFile(file); err != nil || !bytes.HasPrefix(raw, []byte("SQLite format")) {
		t.Fatal("default export required a working keychain")
	}
	a.importLibraryKeys(&datadir.LibraryKeys{Providers: a.prefs.Providers, Values: map[string]string{"llm.openai": "new"}})
	if !strings.Contains(strings.Join(a.toasts, " "), "could not be saved") || ring.m["llm.openai"] != "original" {
		t.Fatal("unreadable key was treated as missing")
	}
}

func TestLibraryChecksTheActiveProviderAddress(t *testing.T) {
	local := settings.Providers{LLM: []settings.Provider{{ID: "openai"}}, ASR: []settings.Provider{{ID: "openai"}}}
	duplicates := []settings.Provider{{ID: "openai", Endpoint: "https://example.org/v1"}, {ID: "openai"}}
	other := settings.Providers{LLM: duplicates, ASR: duplicates}
	for _, pair := range [][2]settings.Providers{{local, other}, {other, local}} {
		ring := &memKeys{m: map[string]string{}}
		_, failed, skipped := restoreLibraryKeys(ring, pair[0], &datadir.LibraryKeys{Providers: pair[1], Values: map[string]string{"llm.openai": "example-key", "asr.openai": "example-speech-key"}})
		if failed || !skipped || len(ring.m) != 0 {
			t.Fatal("a duplicate setup hid the active service address")
		}
	}
	ring := &memKeys{m: map[string]string{"llm.openai": "keep-local"}}
	_, failed, skipped := restoreLibraryKeys(ring, local, &datadir.LibraryKeys{Providers: local, Values: map[string]string{"llm.openai": "example-key"}})
	if failed || skipped || ring.m["llm.openai"] != "keep-local" {
		t.Fatal("replaced an existing key")
	}
}
