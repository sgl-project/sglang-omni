package main

import (
	"bytes"
	"encoding/xml"
	"flag"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	ioscore "github.com/sgl-project/sglang-omni/Voxt/ios/voxtcore"
)

const macLibrarySamplePath = "testdata/library/mac-export.voxtlibrary"

var regenerateMacLibrarySample = flag.Bool("update-library-sample", false, "regenerate the fake-key Mac library sample for the iOS owner")

func roundTripRules() appctx.Rules {
	return appctx.Rules{Version: appctx.Version, Groups: []appctx.Group{{
		ID: "roundtrip-group", Name: "Synthetic messenger", Enabled: true,
		Prompt: "Use the synthetic round-trip tone.", AutoKey: "Return",
		Apps: []appctx.App{{BundleID: "example.messenger", Name: "Synthetic Messenger"}},
		URLs: []string{"messages.example.org"}, Features: appctx.DefaultFeatures,
		TranscribeCleanup: appctx.CleanupOn,
	}}}
}

func roundTripTerms() []store.Term {
	at := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)
	return []store.Term{{
		ID: "roundtrip-term", Term: "RoundTrip", Aliases: []string{"Round Trip"},
		Note: "Synthetic dictionary term", Enabled: true, CreatedAt: at, UpdatedAt: at,
	}}
}

func roundTripSnippets() []snippet.Snippet {
	return []snippet.Snippet{{ID: "roundtrip-snippet", Trigger: "my test address", Text: "test@example.org"}}
}

func seedRoundTripLibrary(t *testing.T, a *app) {
	t.Helper()
	a.updateSettings(func(s *settings.Settings) {
		s.General.MainLanguage = "zh"
		s.General.OtherLanguages = []string{"en", "ja"}
		s.Providers.LLM = []settings.Provider{
			{ID: "deepseek", Endpoint: "https://api.deepseek.com/v1", Model: "deepseek-chat"},
			{ID: "custom-2", Endpoint: "https://models.example.org/v1", Model: "synthetic-custom-model"},
		}
		s.Providers.ASR = []settings.Provider{{
			ID: "openai", Model: "gpt-4o-mini-transcribe", RecognitionPrompt: "Synthetic speech context",
		}}
		s.Features.Transcribe.LLM, s.Features.Transcribe.ASR = "deepseek", "openai"
		s.Features.Transcribe.Enhance, s.Features.Transcribe.Cleanup = true, true
		s.Features.Transcribe.Prompt = "Synthetic transcribe prompt"
		s.Features.Translate.LLM, s.Features.Translate.ASR = "custom-2", "openai"
		s.Features.Translate.Cleanup, s.Features.Translate.Target = true, "ja"
		s.Features.Translate.Prompt = "Synthetic translate prompt"
		s.Features.Rewrite.LLM, s.Features.Rewrite.ASR = "deepseek", "openai"
		s.Features.Rewrite.Cleanup, s.Features.Rewrite.Prompt = true, "Synthetic rewrite prompt"
		s.Dictionary.Enabled = true
		s.Dictionary.SpeechContext = "Synthetic dictionary context"
		s.Dictionary.Notes = "Synthetic dictionary notes"
	})
	rules, err := roundTripRules().Marshal()
	if err != nil {
		t.Fatal(err)
	}
	if err := a.lib.store.Documents().Put(t.Context(), appctx.Key, rules); err != nil {
		t.Fatal(err)
	}
	for _, term := range roundTripTerms() {
		if err := a.lib.store.Dictionary().Put(t.Context(), term); err != nil {
			t.Fatal(err)
		}
	}
	snippets, err := (snippet.List{Snippets: roundTripSnippets()}).Marshal()
	if err != nil {
		t.Fatal(err)
	}
	if err := a.lib.store.Documents().Put(t.Context(), snippet.Key, snippets); err != nil {
		t.Fatal(err)
	}
}

func exportRoundTripLibrary(t *testing.T, a *app, dst string, withKeys bool) {
	t.Helper()
	oldSave := chooseExportFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(dst) }
	t.Cleanup(func() { chooseExportFile = oldSave })
	a.exportLibrary(withKeys)
}

// importRoundTripLibrary follows the Storage action through its restart and
// returns the restored data folder and the keys awaiting the Keychain.
func importRoundTripLibrary(t *testing.T, b *app, src string, withKeys bool) (string, *datadir.LibraryKeys) {
	t.Helper()
	oldOpen, oldRelaunch := chooseLibraryFile, appRelaunch
	relaunched := false
	chooseLibraryFile = func(_ *app, then func(string)) { then(src) }
	appRelaunch = func() { relaunched = true }
	t.Cleanup(func() { chooseLibraryFile, appRelaunch = oldOpen, oldRelaunch })
	b.importLibrary(withKeys)
	if !relaunched {
		t.Fatalf("the library did not take the Storage import and restart path; toasts: %q", b.toasts)
	}
	dir := b.dataDir()
	b.lib.close()
	_, keys, err := datadir.ResolveWithLibraryKeys(dir)
	if err != nil {
		t.Fatal(err)
	}
	return dir, keys
}

func requireRoundTripContents(t *testing.T, restored *app, rules appctx.Rules) {
	t.Helper()
	terms, err := restored.lib.store.Dictionary().List(t.Context(), "")
	if err != nil {
		t.Fatal(err)
	}
	for i := range terms {
		terms[i].CreatedAt = terms[i].CreatedAt.UTC()
		terms[i].UpdatedAt = terms[i].UpdatedAt.UTC()
	}
	if !reflect.DeepEqual(terms, roundTripTerms()) {
		t.Errorf("restored dictionary = %+v, want %+v", terms, roundTripTerms())
	}
	raw, ok, err := restored.lib.store.Documents().Get(t.Context(), appctx.Key)
	if err != nil || !ok {
		t.Fatalf("restored rules missing: %v %v", ok, err)
	}
	gotRules, err := appctx.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	if want := rules.Normalized(); !reflect.DeepEqual(gotRules, want) {
		t.Errorf("restored rules = %+v, want %+v", gotRules, want)
	}
	gotSnippets, err := readSnippets(t.Context(), restored.lib.store.Documents())
	if err != nil {
		t.Fatal(err)
	}
	if want := (snippet.List{Snippets: roundTripSnippets()}); !reflect.DeepEqual(gotSnippets, want) {
		t.Errorf("restored snippets = %+v, want %+v", gotSnippets, want)
	}
}

func requireRoundTripFeatures(t *testing.T, got, want settings.Features) {
	t.Helper()
	for _, feature := range []struct {
		name      string
		got, want settings.Feature
	}{
		{"Transcribe", got.Transcribe.Feature, want.Transcribe.Feature},
		{"Translate", got.Translate.Feature, want.Translate.Feature},
		{"Rewrite", got.Rewrite.Feature, want.Rewrite.Feature},
	} {
		if feature.got.ASR != feature.want.ASR || feature.got.LLM != feature.want.LLM {
			t.Errorf("%s selection = (ASR %q, LLM %q), want (ASR %q, LLM %q)",
				feature.name, feature.got.ASR, feature.got.LLM, feature.want.ASR, feature.want.LLM)
		}
	}
}

// TestLibraryStorageRoundTripMacToMac drives the same Storage export and
// import actions as the UI, including the restart that completes the import.
func TestLibraryStorageRoundTripMacToMac(t *testing.T) {
	for _, test := range []struct {
		name      string
		withKeys  bool
		populated bool
	}{
		{name: "empty target without keys"},
		{name: "empty target with keys", withKeys: true},
		{name: "target with another provider", withKeys: true, populated: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			sourceKeys := map[string]string{
				"llm.deepseek": "example-deepseek-secret", "llm.custom-2": "example-custom-secret",
				"asr.openai": "example-speech-secret",
			}
			useKeys(t, &memKeys{m: maps.Clone(sourceKeys)})
			source, _, _ := newTestApp(t)
			seedRoundTripLibrary(t, source)
			wantSettings := source.prefs
			file := filepath.Join(t.TempDir(), "mac-round-trip.voxtlibrary")
			exportRoundTripLibrary(t, source, file, test.withKeys)

			targetKeys := &memKeys{m: map[string]string{}}
			useKeys(t, targetKeys)
			target, _, _ := newTestApp(t)
			wantFeatures := wantSettings.Features
			if test.populated {
				targetKeys.m["llm.openai"] = "keep-local-secret"
				target.updateSettings(func(s *settings.Settings) {
					s.Providers.LLM = []settings.Provider{{ID: "openai", Endpoint: "https://local-openai.example/v1", Model: "local-model"}}
					s.Features.Transcribe.LLM, s.Features.Translate.LLM, s.Features.Rewrite.LLM = "openai", "openai", "openai"
				})
				wantFeatures = wantSettings.Features
				wantFeatures.Transcribe.LLM = "openai"
				wantFeatures.Translate.LLM = "openai"
				wantFeatures.Rewrite.LLM = "openai"
			} else if len(target.prefs.Providers.LLM) != 0 || len(target.prefs.Providers.ASR) != 0 {
				t.Fatal("the empty-target case did not start empty")
			}
			dir, keys := importRoundTripLibrary(t, target, file, test.withKeys)
			restored, _, _ := newTestAppIn(t, dir)
			if keys != nil {
				restored.importLibraryKeys(keys)
			}

			requireRoundTripFeatures(t, restored.prefs.Features, wantFeatures)
			if test.populated {
				got := restored.prefs.Providers.LLM
				if len(got) != 3 || got[0].ID != "openai" || got[0].Model != "local-model" ||
					got[0].Endpoint != "https://local-openai.example/v1" || got[1].ID != "deepseek" || got[2].ID != "custom-2" {
					t.Errorf("merged providers = %+v, want the local OpenAI setup followed by both imported services", got)
				}
			} else if !reflect.DeepEqual(restored.prefs.Providers, wantSettings.Providers) {
				t.Errorf("restored providers = %+v, want %+v", restored.prefs.Providers, wantSettings.Providers)
			}
			requireRoundTripContents(t, restored, roundTripRules())

			wantKeys := map[string]string{}
			if test.populated {
				wantKeys["llm.openai"] = "keep-local-secret"
			}
			if test.withKeys {
				maps.Copy(wantKeys, sourceKeys)
			}
			if !maps.Equal(targetKeys.m, wantKeys) {
				t.Errorf("restored keys = %v, want %v", targetKeys.m, wantKeys)
			}
		})
	}
}

// TestIOSWrittenLibraryImportsThroughStorage imports a library produced by
// the iOS writer. A .voxtsettings name would instead enter the legacy UI.
func TestIOSWrittenLibraryImportsThroughStorage(t *testing.T) {
	file := filepath.Join(t.TempDir(), "from-ios.voxtlibrary")
	if err := ioscore.WriteLibrary(t.Context(), file, ioscore.Library{
		MainLanguage: "zh", OtherLanguages: []string{"en"},
		Transcribe: ioscore.Feature{Cleanup: true, Prompt: "iOS transcribe prompt"},
		Translate:  ioscore.Feature{Cleanup: true}, TargetLanguage: "ja",
		LanguageModel: &ioscore.Provider{Preset: "deepseek", Model: "deepseek-chat"},
		Speech:        &ioscore.SpeechProvider{Preset: "openai", Model: "gpt-4o-mini-transcribe"},
		Dictionary:    ioscore.LibraryDict{Enabled: true, Terms: []ioscore.Term{{Term: "RoundTrip", Aliases: []string{"Round Trip"}}}},
		Snippets:      []ioscore.Snippet{{Trigger: "my test address", Text: "test@example.org"}},
		Keys:          map[string]string{"llm.deepseek": "example-ios-deepseek-key", "asr.remote": "example-ios-speech-key"},
	}); err != nil {
		t.Fatal(err)
	}
	targetKeys := &memKeys{m: map[string]string{}}
	useKeys(t, targetKeys)
	target, _, _ := newTestApp(t)
	dir, keys := importRoundTripLibrary(t, target, file, true)
	restored, _, _ := newTestAppIn(t, dir)
	if keys != nil {
		restored.importLibraryKeys(keys)
	}
	if restored.prefs.General.MainLanguage != "zh" || len(restored.prefs.Providers.LLM) != 1 ||
		restored.prefs.Providers.LLM[0].ID != "deepseek" || len(restored.prefs.Providers.ASR) != 1 ||
		restored.prefs.Providers.ASR[0].ID != "openai" {
		t.Errorf("iOS import restored providers %+v and language %q", restored.prefs.Providers, restored.prefs.General.MainLanguage)
	}
	if restored.prefs.Features.Transcribe.LLM != "deepseek" || restored.prefs.Features.Transcribe.ASR != "openai" {
		t.Errorf("iOS import restored selections %+v", restored.prefs.Features.Transcribe)
	}
	terms, err := restored.lib.store.Dictionary().List(t.Context(), "")
	if err != nil || len(terms) != 1 || terms[0].Term != "RoundTrip" {
		t.Errorf("iOS import restored dictionary %+v: %v", terms, err)
	}
	snippets, err := readSnippets(t.Context(), restored.lib.store.Documents())
	if err != nil || len(snippets.Snippets) != 1 || snippets.Snippets[0].Text != "test@example.org" {
		t.Errorf("iOS import restored snippets %+v: %v", snippets, err)
	}
	wantKeys := map[string]string{"llm.deepseek": "example-ios-deepseek-key", "asr.openai": "example-ios-speech-key"}
	if !maps.Equal(targetKeys.m, wantKeys) {
		t.Errorf("iOS import restored keys %v, want %v", targetKeys.m, wantKeys)
	}
}

func TestMacLibrarySampleExport(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{
		"llm.deepseek": "example-deepseek-secret", "llm.custom-2": "example-custom-secret",
		"asr.openai": "example-speech-secret",
	}})
	source, _, _ := newTestApp(t)
	seedRoundTripLibrary(t, source)
	dst := filepath.Join(t.TempDir(), "mac-export.voxtlibrary")
	if *regenerateMacLibrarySample {
		dst = macLibrarySamplePath
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	exportRoundTripLibrary(t, source, dst, true)
	got, err := datadir.ReadPortable(t.Context(), dst)
	if err != nil {
		t.Fatal(err)
	}
	if got.Keys["llm.deepseek"] != "example-deepseek-secret" || got.Settings.MainLanguage != "zh" {
		t.Fatal("the generated sample lost its fake key or portable settings")
	}
	if *regenerateMacLibrarySample {
		return
	}
	want, err := datadir.ReadPortable(t.Context(), macLibrarySamplePath)
	if err != nil {
		t.Fatalf("read checked-in iOS sample (regenerate with go test ./app -run '^TestMacLibrarySampleExport$' -update-library-sample): %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatal("the checked-in Mac export sample is stale; regenerate it with go test ./app -run '^TestMacLibrarySampleExport$' -update-library-sample")
	}
}

// plistFilenameExtensions reads public.filename-extension arrays without
// depending on the order of the other keys in Voxt-Info.plist.
func plistFilenameExtensions(t *testing.T, path string) []string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	decoder := xml.NewDecoder(bytes.NewReader(raw))
	var key string
	inExtensions := false
	var extensions []string
	for {
		token, err := decoder.Token()
		if err != nil {
			break
		}
		switch element := token.(type) {
		case xml.StartElement:
			switch element.Name.Local {
			case "key":
				if err := decoder.DecodeElement(&key, &element); err != nil {
					t.Fatal(err)
				}
			case "array":
				inExtensions = key == "public.filename-extension"
			case "string":
				if inExtensions {
					var value string
					if err := decoder.DecodeElement(&value, &element); err != nil {
						t.Fatal(err)
					}
					extensions = append(extensions, value)
				}
			}
		case xml.EndElement:
			if element.Name.Local == "array" {
				inExtensions = false
			}
		}
	}
	return extensions
}

func TestMacExportSuffixesAreDeclaredByIOS(t *testing.T) {
	a, _, _ := newTestApp(t)
	var suggested string
	oldSave := chooseExportFile
	chooseExportFile = func(_ *app, _, name string, _ func(string)) { suggested = name }
	t.Cleanup(func() { chooseExportFile = oldSave })
	a.exportLibrary(false)
	if filepath.Ext(suggested) == "" {
		t.Fatalf("the Mac export suggested %q without a suffix", suggested)
	}
	// TestMain keeps the app tests at the module root, beside Voxt/ios.
	extensions := plistFilenameExtensions(t, filepath.Join("ios", "App", "Support", "Voxt-Info.plist"))
	found := false
	for _, extension := range extensions {
		found = found || extension == filepath.Ext(suggested)[1:]
	}
	if !found {
		t.Fatalf("Mac export suffix %q is absent from the iOS filename-extension declarations %v", filepath.Ext(suggested), extensions)
	}
}
