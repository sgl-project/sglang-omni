package datadir

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// A Mac's export reads back as its portable settings, terms and snippets,
// also from a folder the app may only read.
func TestReadPortableFromExport(t *testing.T) {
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
	now := time.Now()
	if err := st.Dictionary().Put(ctx, store.Term{ID: "t1", Term: "Kubernetes", Enabled: true, CreatedAt: now, UpdatedAt: now}); err != nil {
		t.Fatal(err)
	}
	doc, _ := json.Marshal(snippet.List{Snippets: []snippet.Snippet{{ID: "s1", Trigger: "my mail", Text: "name@example.com"}}})
	if err := st.Documents().Put(ctx, snippet.Key, doc); err != nil {
		t.Fatal(err)
	}
	st.Close()
	out := t.TempDir()
	file := filepath.Join(out, "a.voxtlibrary")
	if err := ExportLibrary(ctx, mac, file, nil); err != nil {
		t.Fatal(err)
	}

	if err := os.Chmod(out, 0o500); err != nil { // an AirDrop inbox the app may only read
		t.Fatal(err)
	}
	defer os.Chmod(out, 0o700)
	lib, err := ReadPortable(ctx, file)
	if err != nil {
		t.Fatal(err)
	}
	if lib.Settings.MainLanguage != "zh" || lib.Settings.Transcribe.LLM != "deepseek" || len(lib.Settings.LLM) != 1 {
		t.Fatalf("settings = %+v", lib.Settings)
	}
	if len(lib.Terms) != 1 || lib.Terms[0].Term != "Kubernetes" || len(lib.Snippets) != 1 || lib.Snippets[0].Trigger != "my mail" {
		t.Fatalf("terms %+v snippets %+v", lib.Terms, lib.Snippets)
	}
}

// What the iPhone writes (terms without ids) reads back, and the Mac's
// whole-library import accepts it.
func TestWritePortableRoundTrip(t *testing.T) {
	ctx := context.Background()
	in := PortableLibrary{
		Settings: settings.Portable{MainLanguage: "zh", Transcribe: settings.PortableFeature{LLM: "openai", Prompt: "p", Enhance: true, Cleanup: true},
			LLM: []settings.Provider{{ID: "openai", Model: "gpt-5"}}},
		Terms:    []store.Term{{Term: "Voxt", Enabled: true}, {Term: "SGLang", Aliases: []string{"s g lang"}, Enabled: true}},
		Snippets: []snippet.Snippet{{Trigger: "addr", Text: "1 Main St"}},
	}
	file := filepath.Join(t.TempDir(), "phone.voxtlibrary")
	if err := WritePortable(ctx, in, file); err != nil {
		t.Fatal(err)
	}
	got, err := ReadPortable(ctx, file)
	if err != nil {
		t.Fatal(err)
	}
	if got.Settings.MainLanguage != "zh" || got.Settings.Transcribe.LLM != "openai" || got.Settings.Transcribe.Prompt != "p" || !got.Settings.Transcribe.Enhance {
		t.Fatalf("settings = %+v", got.Settings.Transcribe)
	}
	if len(got.Terms) != 2 || got.Terms[0].ID == "" || got.Terms[0].ID == got.Terms[1].ID || len(got.Snippets) != 1 {
		t.Fatalf("terms %+v snippets %+v", got.Terms, got.Snippets)
	}
	if err := StageImport(ctx, t.TempDir(), file, false); err != nil {
		t.Fatalf("the whole-library import refused the phone's file: %v", err)
	}
	if got.Keys != nil {
		t.Fatalf("keys came along unasked: %v", got.Keys)
	}
}

// API keys travel only when the export asked for them.
func TestWritePortableKeys(t *testing.T) {
	ctx := context.Background()
	file := filepath.Join(t.TempDir(), "keys.voxtlibrary")
	in := PortableLibrary{Keys: map[string]string{"llm.deepseek": "sk-1", "asr.aliyun": "sk-2"}}
	if err := WritePortable(ctx, in, file); err != nil {
		t.Fatal(err)
	}
	got, err := ReadPortable(ctx, file)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Keys) != 2 || got.Keys["llm.deepseek"] != "sk-1" || got.Keys["asr.aliyun"] != "sk-2" {
		t.Fatalf("keys = %v", got.Keys)
	}

	// Imported as a whole library, the file leaves its keys behind.
	dir := t.TempDir()
	if err := StageImport(ctx, dir, file, false); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(dir, importedDB+"*")) // the database and any journal beside it
	for _, f := range files {
		if b, err := os.ReadFile(f); err != nil || bytes.Contains(b, []byte("sk-1")) {
			t.Fatalf("%s still holds an API key (%v)", filepath.Base(f), err)
		}
	}
	if len(files) == 0 {
		t.Fatal("nothing staged")
	}
}

func TestReadPortableRefusesOtherFiles(t *testing.T) {
	file := filepath.Join(t.TempDir(), "x.voxtlibrary")
	os.WriteFile(file, []byte("not a database"), 0o600)
	if _, err := ReadPortable(context.Background(), file); err == nil {
		t.Fatal("read a file that is not a library")
	}
}

// The iPhone's snippets have no ids; adopted as a whole library, each
// needs its own, or deleting one deletes them all.
func TestWritePortableGivesSnippetsIDs(t *testing.T) {
	ctx := context.Background()
	file := filepath.Join(t.TempDir(), "phone.voxtlibrary")
	in := PortableLibrary{Snippets: []snippet.Snippet{{Trigger: "my mail", Text: "a@b.c"}, {Trigger: "my phone", Text: "123"}}}
	if err := WritePortable(ctx, in, file); err != nil {
		t.Fatal(err)
	}
	got, err := ReadPortable(ctx, file)
	if err != nil || len(got.Snippets) != 2 {
		t.Fatalf("%v %+v", err, got.Snippets)
	}
	if a, b := got.Snippets[0].ID, got.Snippets[1].ID; a == "" || b == "" || a == b {
		t.Fatalf("ids %q %q", a, b)
	}
}
