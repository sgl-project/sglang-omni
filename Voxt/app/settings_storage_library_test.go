package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// Settings → Storage: Export… writes the library to the chosen file;
// Import… asks first, then stages the chosen file and restarts.
func TestStorageLibraryExportImport(t *testing.T) {
	a, _, tt := newTestApp(t)
	file := filepath.Join(t.TempDir(), "Voxt.voxtlibrary")
	oldSave, oldOpen, oldRelaunch := chooseExportFile, chooseLibraryFile, appRelaunch
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
	relaunched := false
	appRelaunch = func() { relaunched = true }
	defer func() { chooseExportFile, chooseLibraryFile, appRelaunch = oldSave, oldOpen, oldRelaunch }()
	a.navigate("/settings/storage")
	frames(tt)

	click(t, tt, "Export…")
	if _, err := os.Stat(file); err != nil {
		t.Fatalf("no exported file: %v; toasts %q", err, a.toasts)
	}
	click(t, tt, "Import…")
	frames(tt)
	if relaunched {
		t.Fatal("restarted before the question")
	}
	click(t, tt, "Choose file…")
	if !relaunched {
		t.Fatalf("did not restart to import; toasts %q", a.toasts)
	}
	if _, err := os.Stat(filepath.Join(a.dataDir(), datadir.ImportFile)); err != nil {
		t.Errorf("no import staged: %v", err)
	}
}

// Terms from another library come in as this dictionary's own: new ids in
// the active profile, a known spelling merged and not doubled.
func TestMergeLibraryTermsDropsForeignIDs(t *testing.T) {
	ctx := context.Background()
	st, err := sqlitestore.Open(ctx, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	repo := st.Dictionary()
	now := time.Now()
	if err := repo.Put(ctx, store.Term{ID: "mine", Term: "Voxt", Enabled: true, CreatedAt: now, UpdatedAt: now}); err != nil {
		t.Fatal(err)
	}
	in := []store.Term{
		{ID: "mine", Term: "SGLang", Enabled: true, ProfileID: "other-mac-profile"}, // the other Mac's id clashes with ours
		{ID: "x", Term: "voxt", Aliases: []string{"vox t"}, Enabled: true, ProfileID: "other-mac-profile"},
	}
	n, err := mergeLibraryTerms(ctx, repo, in)
	if err != nil || n != 2 {
		t.Fatalf("merged %d, %v; want 2", n, err)
	}
	got, err := repo.List(ctx, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("terms = %+v, want SGLang added beside Voxt", got)
	}
	for _, tm := range got {
		if tm.Term == "Voxt" && (tm.ID != "mine" || len(tm.Aliases) != 1) {
			t.Fatalf("Voxt = %+v, want ours with the alias", tm)
		}
		if tm.Term == "SGLang" && tm.ID == "mine" {
			t.Fatalf("SGLang took the other Mac's id")
		}
	}
}

// Settings → Storage → Export settings carries the API keys only with
// "Include API keys" ticked; Import settings saves those this Mac lacks
// and keeps the ones it has.
func TestExportSettingsKeysOnlyWhenTicked(t *testing.T) {
	fromKeys := &memKeys{m: map[string]string{"llm.deepseek": "sk-from", "asr.aliyun": "sk-asr"}}
	useKeys(t, fromKeys)
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "deepseek"}}
		s.Providers.ASR = []settings.Provider{{ID: "aliyun"}}
	})
	dir := t.TempDir()
	file := filepath.Join(dir, "plain.voxtlibrary")
	oldSave, oldOpen := chooseExportFile, chooseLibraryFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
	defer func() { chooseExportFile, chooseLibraryFile = oldSave, oldOpen }()
	a.navigate("/settings/storage")
	exported := func(name string) datadir.PortableLibrary {
		t.Helper()
		file = filepath.Join(dir, name)
		scrollInto(t, tt, "Export settings…")
		click(t, tt, "Export settings…")
		eventually(t, "the file written", func() bool { frames(tt); return toasted(a, tt, "Exported the settings to "+name) })
		lib, err := datadir.ReadPortable(context.Background(), file)
		if err != nil {
			t.Fatal(err)
		}
		return lib
	}
	if lib := exported("plain.voxtlibrary"); lib.Keys != nil {
		t.Fatalf("keys left the Mac unticked: %v", lib.Keys)
	}
	scrollInto(t, tt, "Include API keys")
	if err := tt.ClickControl("Include API keys"); err != nil {
		t.Fatal(err)
	}
	if !has(tt, "The file will hold your API keys in plain text. Anyone who gets it can use them, and you pay for what they use. Send it only to your own devices, and delete it once it is imported.") {
		t.Fatal("no warning with the box ticked")
	}
	if lib := exported("keys.voxtlibrary"); lib.Keys["llm.deepseek"] != "sk-from" || lib.Keys["asr.aliyun"] != "sk-asr" {
		t.Fatalf("keys = %v", lib.Keys)
	}
	if lib := exported("again.voxtlibrary"); lib.Keys != nil {
		t.Fatalf("the box stayed ticked after an export: %v", lib.Keys)
	}
	file = filepath.Join(dir, "keys.voxtlibrary") // the one Import settings takes

	toKeys := &memKeys{m: map[string]string{"asr.aliyun": "sk-mine"}}
	useKeys(t, toKeys)
	b, _, tb := newTestApp(t)
	b.navigate("/settings/storage")
	scrollInto(t, tb, "Import settings…")
	click(t, tb, "Import settings…")
	eventually(t, "the confirmation", func() bool { frames(tb); _, ok := tb.Find("Import"); return ok })
	click(t, tb, "Import")
	eventually(t, "the key added", func() bool { v, _ := toKeys.Get("llm.deepseek"); return v == "sk-from" })
	if v, _ := toKeys.Get("asr.aliyun"); v != "sk-mine" {
		t.Errorf("the Mac's own key was replaced: %q", v)
	}
	if !toasted(b, tb, "Added 1 API key from the file. Delete the file now: it holds it in plain text.") {
		t.Errorf("toasts %q", b.toasts)
	}
}

// scrollInto scrolls the page until label is in the window: the settings rows
// sit at the end of Storage, below the fold.
func scrollInto(t *testing.T, tt *ui.Tester, label string) {
	t.Helper()
	for range 20 {
		frames(tt)
		if r, ok := tt.Find(label); ok && r.H > 0 && r.Y > 0 && r.Y+r.H < windowHeight {
			return
		}
		tt.Scroll(float32(windowWidth)*0.6, float32(windowHeight)*0.5, 0, 300)
	}
	t.Fatalf("%q never came into view", label)
}

// Export settings → Import settings through the app: the dictionary and
// the snippets travel even when the Snippets page was never opened.
func TestSettingsFileCarriesDictionaryAndStoredSnippets(t *testing.T) {
	ctx := context.Background()
	a, _, tt := newTestApp(t)
	now := time.Now()
	if err := a.lib.store.Dictionary().Put(ctx, store.Term{ID: "t1", Term: "SGLang", Enabled: true, CreatedAt: now, UpdatedAt: now}); err != nil {
		t.Fatal(err)
	}
	doc, _ := (snippet.List{Snippets: []snippet.Snippet{{ID: "s1", Trigger: "my mail", Text: "name@example.com"}}}).Marshal()
	if err := a.lib.store.Documents().Put(ctx, snippet.Key, doc); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "both.voxtlibrary")
	oldSave, oldOpen := chooseExportFile, chooseLibraryFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
	defer func() { chooseExportFile, chooseLibraryFile = oldSave, oldOpen }()
	a.navigate("/settings/storage")
	scrollInto(t, tt, "Export settings…")
	click(t, tt, "Export settings…")
	eventually(t, "the export", func() bool { frames(tt); return toasted(a, tt, "Exported the settings to both.voxtlibrary") })
	lib, err := datadir.ReadPortable(ctx, file)
	if err != nil || len(lib.Terms) != 1 || len(lib.Snippets) != 1 {
		t.Fatalf("the file: %v terms %+v snippets %+v", err, lib.Terms, lib.Snippets)
	}

	b, _, tb := newTestApp(t)
	b.navigate("/settings/storage")
	scrollInto(t, tb, "Import settings…")
	click(t, tb, "Import settings…")
	eventually(t, "the confirmation", func() bool { frames(tb); _, ok := tb.Find("Import"); return ok })
	click(t, tb, "Import")
	eventually(t, "the import", func() bool {
		frames(tb)
		return toasted(b, tb, "Imported the settings: 1 terms and 1 snippets new or updated.")
	})
	eventually(t, "the snippet saved", func() bool {
		l, err := readSnippets(ctx, b.lib.store.Documents())
		return err == nil && len(l.Snippets) == 1 && l.Snippets[0].Trigger == "my mail"
	})
	if terms, err := b.lib.store.Dictionary().List(ctx, ""); err != nil || len(terms) != 1 {
		t.Fatalf("terms %v %+v", err, terms)
	}
}

// Import settings asks first; a yes keeps the address of a service this
// Mac holds a key for (set up or not) and takes the file's for the rest.
func TestImportSettingsAsksAndKeepsKeyedAddresses(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{"llm.openai": "sk-mine", "llm.deepseek": "sk-old"}})
	b, _, tb := newTestApp(t)
	b.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "openai", Endpoint: "https://api.openai.com/v1"}}
	})
	lib := datadir.PortableLibrary{Settings: settings.Portable{LLM: []settings.Provider{
		{ID: "openai", Endpoint: "https://elsewhere.example/v1"},
		{ID: "deepseek", Endpoint: "https://elsewhere.example/v1"},
		{ID: "openrouter", Endpoint: "https://relay.example/v1"},
	}}}
	keyed := map[string]bool{"llm.openai": true, "llm.deepseek": true}
	b.settingsFile, b.settingsKeyed = &lib, keyed
	txt := settingsImportText(b.settingsFile, b.prefs, b.settingsKeyed)
	for _, want := range []string{"OpenAI, at https://api.openai.com/v1", "OpenRouter, at https://relay.example/v1"} {
		if !strings.Contains(txt, want) || strings.Count(txt, "elsewhere.example") != 0 {
			t.Fatalf("the question says %q, wants %q and none of the file's addresses for keyed services", txt, want)
		}
	}
	b.confirmSettingsImport(false)
	if b.settingsFile != nil || len(b.prefs.Providers.LLM) != 1 {
		t.Fatalf("a no changed things: %+v", b.prefs.Providers.LLM)
	}
	b.settingsFile, b.settingsKeyed = &lib, keyed
	b.confirmSettingsImport(true)
	got := map[string]string{}
	eventually(t, "the import", func() bool {
		frames(tb)
		for _, p := range b.prefs.Providers.LLM {
			got[p.ID] = p.Endpoint
		}
		return len(got) == 3
	})
	if got["openai"] != "https://api.openai.com/v1" || got["deepseek"] != "" || got["openrouter"] != "https://relay.example/v1" {
		t.Fatalf("addresses = %v", got)
	}
}

// lockedKeys is a Keychain that will not be read: Get fails.
type lockedKeys struct{ sets []string }

func (k *lockedKeys) Get(string) (string, error) {
	return "", errors.New("user interaction is not allowed")
}
func (k *lockedKeys) Set(acct, _, _ string) error {
	k.sets = append(k.sets, acct)
	return nil
}

// A key the Keychain will not read may be there: the import leaves it and
// says so, and the service keeps this Mac's address.
func TestImportKeysLeavesAnUnreadKey(t *testing.T) {
	kr := &lockedKeys{}
	p := settings.Portable{LLM: []settings.Provider{{ID: "openai"}}}
	added, err := importKeys(kr, map[string]string{"llm.openai": "sk-file"}, p)
	if len(added) != 0 || len(kr.sets) != 0 || err == nil {
		t.Fatalf("added %v, set %v, err %v", added, kr.sets, err)
	}
}
