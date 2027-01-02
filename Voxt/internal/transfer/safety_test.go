package transfer

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestGuardProviderUntilCommit(t *testing.T) {
	db := sampleDB(t)
	old := settings.Provider{ID: "deepseek", Model: "old", Endpoint: "https://old.example/v1"}
	old.Generation.ExtraBodyJSON = `{"local":"secret"}`
	edit(t, db, func(d *Data) { set(t, d, "providers.llm", []settings.Provider{old}) })
	before := mustRead(t, db)
	fresh := before.Clone()
	other := settings.Provider{ID: "deepseek", Model: "deepseek-chat", Endpoint: "https://new.example/v1"}
	maxOutput := 1024
	other.Generation.MaxOutputTokens = &maxOutput
	other.Generation.ExtraBodyJSON = `{"custom":"private"}`
	set(t, &fresh, "providers.llm", []settings.Provider{other})
	doc := exported(t, fresh, Source{Sections: []string{Services}})
	if len(doc.Items) != 1 || bytes.Contains(marshal(doc), []byte("private")) {
		t.Fatal("sensitive generation options")
	}
	const account = "llm.deepseek"
	o := Options{Sections: doc.Sections}
	testSkip := func(reason string) {
		t.Helper()
		p := previewed(t, before, doc, o)
		if p.Changed() || len(p.Changes) != 1 || p.Changes[0].Reason != reason {
			t.Fatal(reason, p.Changes)
		}
	}
	testSkip("confirm-endpoint")
	o.Approved = map[string]string{account: "https://old.example/v1"}
	testSkip("confirm-endpoint")
	o.Approved[account] = other.Endpoint
	testSkip("credential-bound")
	vacant := false
	o.Vacant = func(id string) bool { return vacant && id == account }
	testSkip("credential-bound")
	vacant = true
	p := previewed(t, before, doc, o)
	if !p.Changed() || p.Changes[0].Endpoint != other.Endpoint {
		t.Fatal("safe approval did not apply", p.Changes)
	}
	vacant = false
	if _, err := Commit(t.Context(), db, p); !errors.Is(err, ErrStale) {
		t.Fatal("key added during review", err)
	}
	if fingerprint(mustRead(t, db)) != fingerprint(before) {
		t.Fatal("unsafe write")
	}
	vacant = true
	if _, err := Commit(t.Context(), db, p); err != nil {
		t.Fatal(err)
	}
	moved := as[[]settings.Provider]([]byte(option(mustRead(t, db), "providers.llm")))[0]
	if moved.Endpoint != other.Endpoint || moved.Model != other.Model || moved.Generation.ExtraBodyJSON != old.Generation.ExtraBodyJSON ||
		moved.Generation.MaxOutputTokens == nil || *moved.Generation.MaxOutputTokens != 1024 {
		t.Fatal("lost approved options or local advanced JSON")
	}
	for _, address := range []string{"http://insecure.example", "https://secret@example.com", "https://example.com/?api_key=secret", "https://example.com/secret#key", "https://example.com/sk-example", "file:///private", "https://example.com/%73k-secret"} {
		other.Endpoint = address
		if _, ok := portableProvider("llm", other); ok {
			t.Errorf("unsafe URL %s", address)
		}
	}
	other.ID = "not-a-preset"
	other.Endpoint = "https://safe.example"
	if _, ok := portableProvider("llm", other); ok {
		t.Fatal("unknown service")
	}
}

func TestPolicyAndSelectiveProjection(t *testing.T) {
	db := sampleDB(t)
	before := mustRead(t, db)
	set(t, &before, rewrite, "local")
	fresh := before.Clone()
	set(t, &fresh, rewrite, "other")
	set(t, &fresh, meeting, "new summary")
	set(t, &fresh, "appearance.theme", "dark")
	fresh.Terms = []TermRow{exampleTerm("x", "Term")}
	doc := exported(t, fresh, Source{Sections: Sections})
	p := previewed(t, before, doc, Options{Policy: Local})
	if option(p.After, rewrite) != `"local"` || option(p.After, meeting) != `"new summary"` || len(p.After.Terms) != 1 || p.blocked() {
		t.Fatal("local policy suppressed unrelated additions", p.Changes)
	}
	filtered, err := Select(doc, Source{Sections: []string{Prompts}})
	if err != nil || !slices.Equal(filtered.Sections, []string{Prompts}) || len(filtered.Items) == 0 {
		t.Fatal(err)
	}
	for _, it := range filtered.Items {
		if it.Section() != Prompts {
			t.Fatal("unexpected category in re-export", it.Key())
		}
	}
	raw := string(marshal(filtered))
	for _, bad := range []string{
		strings.Replace(raw, `"format":`, `"Format":`, 1),
		strings.Replace(raw, `"format":`, `"Format":"voxt-settings","format":`, 1),
		strings.Replace(raw, `"formatVersion":1`, `"formatVersion":2`, 1),
		strings.Replace(raw, `"databaseVersion":14`, `"databaseVersion":15`, 1),
		strings.Replace(raw, `"settingsVersion":8`, `"settingsVersion":9`, 1),
		raw + "{}",
	} {
		if _, err := decodeDocument([]byte(bad)); err == nil {
			t.Error("ambiguous or newer protocol accepted")
		}
	}
}

func TestModelProjectionAndShortcuts(t *testing.T) {
	before := mustRead(t, sampleDB(t))
	fresh := before.Clone()
	set(t, &fresh, "features.transcribe.asr", "asr.qwen3-6bit")
	set(t, &fresh, "features.meeting.asr", "asr.fast")
	set(t, &fresh, "features.translate.llm", "deepseek")
	set(t, &fresh, "features.rewrite.llm", "deepseek")
	doc := exported(t, fresh, Source{Platform: "macos", Sections: []string{Models}})
	o := Options{Platform: "windows", Sections: doc.Sections, Available: map[string]string{
		"transcribe/asr.asr.qwen3-6bit": "asr.accurate", "asr.asr.fast": "asr.fast", "translate/llm.deepseek": "deepseek"}}
	p := previewed(t, before, doc, o)
	if p.Count(Skip) != 2 || option(p.After, "features.transcribe.asr") != `"asr.accurate"` ||
		option(p.After, "features.translate.llm") != `"deepseek"` || option(p.After, "features.rewrite.llm") != "" || option(p.After, "features.meeting.asr") != "" {
		t.Fatal("model availability", p.Changes)
	}
	for _, key := range []string{"Command+V", "Option+F4", "Option+Tab", "Fn", "Control+X", "Command+Control+P"} {
		if _, ok := converted(key, "macos", "windows"); ok {
			t.Errorf("unsafe shortcut %s", key)
		}
	}
	if k, ok := converted("RightOption", "macos", "windows"); !ok || k != "RightOption" {
		t.Fatal(k)
	}
	if k, ok := converted("Command+J", "macos", "windows"); !ok || k != "Control+J" {
		t.Fatal(k)
	}
	set(t, &fresh, "features.translate.hotkeys", []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerTap}})
	doc = exported(t, fresh, Source{Platform: "macos", Sections: []string{Shortcuts}})
	p = previewed(t, before, doc, Options{Sections: doc.Sections, Platform: "windows"})
	if p.Changed() || p.Count(Skip) != 1 || p.Changes[0].Reason != "shortcut-conflict" {
		t.Fatal("conflicting shortcuts changed the device", p.Changes)
	}
}

func TestMapBindingAndLocalPreferences(t *testing.T) {
	db := sampleDB(t)
	local := mustRead(t, db)
	g := appctx.NewGroup("x", "Work")
	g.Apps = []appctx.App{{BundleID: "mac.tool", Name: "Ambiguous"}}
	source := local.Clone()
	source.Docs[appctx.Key] = string(marshal(appctx.Rules{Version: 1, Groups: []appctx.Group{g}}))
	doc := exported(t, source, Source{Sections: []string{Rules}})
	o := Options{Sections: doc.Sections, Apps: []appctx.App{{BundleID: "one", Name: "Ambiguous"}, {BundleID: "two", Name: "Ambiguous"}}}
	p := previewed(t, local, doc, o)
	if !strings.Contains(p.Changes[0].Reason, "map-apps") || strings.Contains(p.After.Docs[appctx.Key], "mac.tool") {
		t.Fatal(p.Changes)
	}
	o.MapApps = map[string]appctx.App{"Ambiguous": o.Apps[0]}
	a := previewed(t, local, doc, o)
	o.MapApps["Ambiguous"] = o.Apps[1]
	b := previewed(t, local, doc, o)
	if a.Token == b.Token || !strings.Contains(b.After.Docs[appctx.Key], "two") {
		t.Fatal("preview did not cover local binding")
	}
	cfg := PreferencesFile{Folder: t.TempDir(), Sections: doc.Sections, Mode: Both, Account: NewAccount(), Enabled: true, Mappings: o.MapApps}
	if err := SavePreferences(db, cfg); err != nil {
		t.Fatal(err)
	}
	got, err := LoadPreferences(db)
	if err != nil || got.Mappings["Ambiguous"].BundleID != "two" {
		t.Fatal("mapping not restored", err)
	}
	bytes, err := os.ReadFile(filepath.Join(stateDir(db), "preferences"))
	if err != nil || strings.Contains(string(bytes), "Ambiguous") {
		t.Fatal("local mappings stored as plaintext", err)
	}
}

func TestQuietGateAndBoundaries(t *testing.T) {
	var g Gate
	t0 := time.Unix(100, 0)
	if !g.Due("a", t0) || g.Due("b", t0) || g.Due("c", t0.Add(time.Second)) ||
		g.Due("c", t0.Add(3999*time.Millisecond)) || !g.Due("c", t0.Add(4*time.Second)) || g.Due("c", t0.Add(5*time.Second)) {
		t.Fatal("quiet period not restarted on edits")
	}
	db := sampleDB(t)
	sub := filepath.Join(filepath.Dir(db), "nested")
	if err := os.Mkdir(sub, 0700); err != nil {
		t.Fatal(err)
	}
	for _, dir := range []string{sub, filepath.Dir(db), filepath.Dir(filepath.Dir(db))} {
		if _, err := checkedFolder(db, dir); !errors.Is(err, ErrFolder) {
			t.Fatal("unsafe sync directory", dir, err)
		}
	}
	if err := locked(db, func(dir string, key []byte) error {
		if err := SavePreferences(db, PreferencesFile{}); !errors.Is(err, ErrBusy) {
			t.Fatal("concurrent writer lock", err)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestSyncSeparationSurvivesStorageMoves(t *testing.T) {
	root := t.TempDir()
	cloud := filepath.Join(root, "Cloud")
	target := filepath.Join(cloud, "new", "VoxtNew")
	volume := filepath.VolumeName(root) + string(filepath.Separator)
	if disjoint(root, volume) || disjoint(volume, root) {
		t.Fatal("volume roots cannot be shared")
	}
	if err := CheckMove(filepath.Join(root, "Cloud-local"), cloud); err != nil {
		t.Fatal("path with a common name prefix", err)
	}
	// A disconnected sync root can come back at any time.
	for _, path := range []string{root, cloud, target} {
		if err := CheckMove(path, cloud); !errors.Is(err, ErrFolder) {
			t.Fatal("overlapping offline target", path, err)
		}
	}
	if err := os.Mkdir(cloud, 0700); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(root, "alias")
	err := os.Symlink(cloud, alias)
	if err == nil {
		// Some compatibility layers return success without creating a link.
		_, err = os.Stat(alias)
	}
	if err != nil {
		t.Log("directory symlink unavailable on this host", err)
	} else {
		checkDirectoryAlias(t, alias, cloud)
	}
	if alias := os.Getenv("VOXT_SYNC_TEST_ALIAS"); alias != "" {
		checkDirectoryAlias(t, alias, os.Getenv("VOXT_SYNC_TEST_TARGET"))
	}
	if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("the preflight created the target", err)
	}
}

func checkDirectoryAlias(t *testing.T, alias, cloud string) {
	t.Helper()
	info, err := os.Stat(alias)
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.Stat(cloud)
	if err != nil || !dir.IsDir() || !os.SameFile(info, dir) {
		t.Fatal("expected two names of the same directory", err)
	}
	for _, target := range []string{alias, filepath.Join(alias, "VoxtNew")} {
		if err := CheckMove(target, cloud); !errors.Is(err, ErrFolder) {
			t.Fatal("aliased target", err)
		}
	}
	if _, err := checkedFolder(filepath.Join(cloud, DBName), alias); !errors.Is(err, ErrFolder) {
		t.Fatal("aliased sync folder", err)
	}
}

func TestSpeechTransportSyncWithoutReapproval(t *testing.T) {
	// Valid values pass for asr, cleared for llm, invalid rejected.
	for _, valid := range []string{"", "websocket", "sse", "batch"} {
		p, ok := portableProvider("asr", settings.Provider{ID: "moss", SpeechTransport: valid})
		if !ok || p.SpeechTransport != valid {
			t.Fatalf("asr SpeechTransport=%q: ok=%v got=%q", valid, ok, p.SpeechTransport)
		}
	}
	if _, ok := portableProvider("asr", settings.Provider{ID: "moss", SpeechTransport: "bogus"}); ok {
		t.Fatal("invalid SpeechTransport must be rejected")
	}
	llmP, ok := portableProvider("llm", settings.Provider{ID: "openai", SpeechTransport: "sse"})
	if !ok || llmP.SpeechTransport != "" {
		t.Fatalf("llm SpeechTransport must be cleared: ok=%v got=%q", ok, llmP.SpeechTransport)
	}

	// Changing speechTransport alone does NOT trigger confirm-endpoint / credential-bound.
	db := sampleDB(t)
	edit(t, db, func(d *Data) {
		set(t, d, "providers.asr", []settings.Provider{{ID: "moss", Model: "moss-transcribe-diarize-pro"}})
	})
	before := mustRead(t, db)
	fresh := before.Clone()
	set(t, &fresh, "providers.asr", []settings.Provider{{ID: "moss", Model: "moss-transcribe-diarize-pro", SpeechTransport: "sse"}})
	doc := exported(t, fresh, Source{Sections: []string{Services}})
	p := previewed(t, before, doc, Options{Sections: doc.Sections})
	if !p.Changed() || p.blocked() {
		t.Fatalf("speechTransport change should apply without re-approval: %+v", p.Changes)
	}
	if _, err := Commit(t.Context(), db, p); err != nil {
		t.Fatal(err)
	}
	moved := as[[]settings.Provider]([]byte(option(mustRead(t, db), "providers.asr")))[0]
	if moved.SpeechTransport != "sse" {
		t.Fatalf("got SpeechTransport=%q, want sse", moved.SpeechTransport)
	}
}
