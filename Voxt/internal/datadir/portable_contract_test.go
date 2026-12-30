package datadir

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// The iOS importer calls ReadLibrary, which reaches this same PortableLibrary
// reader and then maps it onto iOS settings. Keep this inventory in step with
// ios/voxtcore/library.go and ios/VoxtKit/Sources/VoxtUI/AppModel.swift.
func TestMacLibraryMatchesIOSImportContract(t *testing.T) {
	ctx := context.Background()
	mac := t.TempDir()
	st, err := sqlitestore.Open(ctx, mac)
	if err != nil {
		t.Fatal(err)
	}
	set, err := settings.Open(ctx, st.Documents(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := set.Update(ctx, func(s *settings.Settings) {
		s.General.MainLanguage = "zh"
		s.Providers.LLM = []settings.Provider{{ID: "deepseek", Model: "deepseek-chat"}}
		s.Features.Transcribe.LLM = "deepseek"
	}); err != nil {
		t.Fatal(err)
	}
	if err := st.Dictionary().Put(ctx, store.Term{ID: "contract-term", Term: "Contract", Enabled: true}); err != nil {
		t.Fatal(err)
	}
	if err := st.Documents().Put(ctx, snippet.Key, []byte(`{"snippets":[{"id":"contract-snippet","trigger":"mail","text":"hello"}]}`)); err != nil {
		t.Fatal(err)
	}
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}

	file := filepath.Join(t.TempDir(), "mac.voxtlibrary")
	keys := map[string]string{"llm.deepseek": "synthetic-contract-key"}
	if err := ExportLibrary(ctx, mac, file, func(settings.Providers) (map[string]string, error) { return keys, nil }); err != nil {
		t.Fatal(err)
	}
	got, err := ReadPortable(ctx, file)
	if err != nil {
		t.Fatal(err)
	}
	if got.Settings.MainLanguage != "zh" || len(got.Terms) != 1 || len(got.Snippets) != 1 || got.Keys["llm.deepseek"] != keys["llm.deepseek"] {
		t.Fatal("the Mac export does not provide the values the iOS reader consumes")
	}

	db, err := sqlite.Open(ctx, file, sqlite.OpenOptions{ReadOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	// history is part of the shared file schema checked by CheckFile. The
	// iOS reader consumes settings, dictionary, snippets and portable keys.
	for table, columns := range map[string][]string{
		"documents":           {"key", "doc", "updated_at"},
		"dictionary_profiles": {"id", "name", "active"},
		"dictionary_terms":    {"profile_id", "id", "term", "aliases", "note", "enabled", "created_at", "updated_at"},
		"history":             {"seq", "id", "kind", "created_at", "raw_text", "result"},
	} {
		rows, err := db.Query(ctx, "SELECT name FROM pragma_table_info(?)", table)
		if err != nil {
			t.Fatalf("iOS import table %s: %v", table, err)
		}
		present := map[string]bool{}
		for _, row := range rows.Values {
			present[fmt.Sprint(row[0])] = true
		}
		for _, column := range columns {
			if !present[column] {
				t.Errorf("the Mac export is missing iOS import column %s.%s", table, column)
			}
		}
	}
	rows, err := db.Query(ctx, "SELECT key FROM documents")
	if err != nil {
		t.Fatal(err)
	}
	present := map[string]bool{}
	for _, row := range rows.Values {
		present[fmt.Sprint(row[0])] = true
	}
	for _, key := range []string{settings.Key, snippet.Key, KeysKey} {
		if !present[key] {
			t.Errorf("the Mac export is missing iOS import document %q", key)
		}
	}
}
