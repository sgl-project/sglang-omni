package datadir

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func makeLibrary(t *testing.T, dir string, s settings.Settings) {
	t.Helper()
	store, err := sqlitestore.Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	putDoc(t, store, settings.Key, string(b))
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
}

func restoreProtectedLibrary(t *testing.T, local, incoming settings.Settings, keys map[string]bool) settings.Settings {
	t.Helper()
	current, source := t.TempDir(), t.TempDir()
	makeLibrary(t, current, local)
	makeLibrary(t, source, incoming)
	file := filepath.Join(t.TempDir(), "backup.voxtlibrary")
	if err := ExportLibrary(t.Context(), source, file, nil); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(t.Context(), current, file, false); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ResolveWithLibraryKeys(current, func(account string) bool { return keys[account] }); err != nil {
		t.Fatal(err)
	}
	got, err := settings.Migrate([]byte(docs(t, current, settings.Key)[0]))
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestLibraryMergesImportedProvidersAndSelections(t *testing.T) {
	for _, localSelection := range []string{"openai", "", "ollama"} {
		t.Run("local selection "+localSelection, func(t *testing.T) {
			local := settings.Defaults()
			local.Providers.LLM = []settings.Provider{{ID: "openai", Endpoint: "https://local-openai.example/v1", Model: "local"}}
			local.Features.Transcribe.LLM = localSelection
			incoming := settings.Defaults()
			incoming.Providers.LLM = []settings.Provider{{ID: "deepseek", Endpoint: "https://api.deepseek.com/v1", Model: "deepseek-chat"}}
			incoming.Features.Transcribe.LLM = "deepseek"

			got := restoreProtectedLibrary(t, local, incoming, nil)
			if len(got.Providers.LLM) != 2 || got.Providers.LLM[0].ID != "openai" || got.Providers.LLM[1].ID != "deepseek" {
				t.Fatalf("providers = %+v, want the local OpenAI setup and the imported DeepSeek setup", got.Providers.LLM)
			}
			if got.Providers.LLM[0].Endpoint != local.Providers.LLM[0].Endpoint || got.Providers.LLM[1].Endpoint != incoming.Providers.LLM[0].Endpoint {
				t.Fatalf("provider addresses = %+v", got.Providers.LLM)
			}
			wantSelection := localSelection
			if wantSelection == "" || wantSelection == "ollama" {
				wantSelection = "deepseek"
			}
			if got.Features.Transcribe.LLM != wantSelection {
				t.Fatalf("Transcribe.LLM = %q, want %q", got.Features.Transcribe.LLM, wantSelection)
			}
		})
	}
}

func TestLibraryFreshHandlingProtectsOldKeychainKeys(t *testing.T) {
	for _, oldKey := range []bool{true, false} {
		t.Run("old key "+map[bool]string{true: "present", false: "absent"}[oldKey], func(t *testing.T) {
			incoming := settings.Defaults()
			incoming.Providers.LLM = []settings.Provider{{ID: "custom-2", Endpoint: "https://models.example.org/v1", Model: "custom-model"}}
			keys := map[string]bool{}
			if oldKey {
				keys["llm.custom-2"] = true
			}
			got := restoreProtectedLibrary(t, settings.Defaults(), incoming, keys)
			wantEndpoint := incoming.Providers.LLM[0].Endpoint
			if oldKey {
				// An old key must not be sent to the file's custom address.
				wantEndpoint = ""
			}
			if len(got.Providers.LLM) != 1 || got.Providers.LLM[0].Endpoint != wantEndpoint {
				t.Fatalf("provider = %+v, want endpoint %q", got.Providers.LLM, wantEndpoint)
			}
		})
	}
}

func TestLibraryGuardsAndPreservesDevice(t *testing.T) {
	ctx := t.Context()
	a, b := t.TempDir(), t.TempDir()
	local, incoming := settings.Defaults(), settings.Defaults()
	local.Providers.LLM = []settings.Provider{{ID: "deepseek", Endpoint: "https://local.example/v1", Model: "a"}}
	local.Features.Transcribe.ASR = "asr.accurate"
	local.Audio.Devices = []string{"local mic"}
	local.Privacy.KeepHistory = false
	incoming.Providers.LLM = []settings.Provider{{ID: "deepseek", Endpoint: "https://other.example/v1", Model: "b"}}
	incoming.Features.Transcribe.ASR = "asr.fast"
	incoming.Features.Rewrite.Prompt = "incoming"
	incoming.Features.Meeting.AutoStart = true
	incoming.General.LaunchAtLogin = true
	makeLibrary(t, a, incoming)
	makeLibrary(t, b, local)
	state := filepath.Join(b, ".voxt-sync")
	if err := os.Mkdir(state, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(state, "preferences"), []byte("private"), 0600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(t.TempDir(), "备份.voxtlibrary")
	if err := ExportLibrary(ctx, a, dst, nil); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, b, dst, false); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, b, dst, false); err == nil {
		t.Fatal("a pending import was replaced")
	}
	// The staged copy must be bound to the file that was reviewed.
	f, err := os.OpenFile(filepath.Join(b, importedDB), os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.WriteString("changed"); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := Resolve(b); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(docs(t, b, settings.Key)[0], "incoming") {
		t.Fatal("consumed a modified library")
	}
	if _, err := os.Stat(state); err != nil {
		t.Fatal("failed import affected local state")
	}
	for range 2 {
		if err := StageImport(ctx, b, dst, false); err != nil {
			t.Fatal(err)
		}
		if _, err := Resolve(b); err != nil {
			t.Fatal(err)
		}
		s, err := settings.Migrate([]byte(docs(t, b, settings.Key)[0]))
		if err != nil {
			t.Fatal(err)
		}
		if s.Features.Rewrite.Prompt != "incoming" || s.Features.Meeting.AutoStart || s.General.LaunchAtLogin ||
			s.Privacy.KeepHistory || s.Features.Transcribe.ASR != "asr.accurate" || len(s.Audio.Devices) != 1 || s.Audio.Devices[0] != "local mic" ||
			len(s.Providers.LLM) != 1 || s.Providers.LLM[0].Endpoint != "https://local.example/v1" {
			t.Fatal("full import changed protected local configuration or lost the incoming prompt")
		}
	}
	if _, err := os.Stat(state); !os.IsNotExist(err) {
		t.Fatal("active sync identity survived full restore")
	}
	past, err := filepath.Glob(filepath.Join(b, BeforeImport+".*"))
	if err != nil || len(past) < 2 {
		t.Fatal("previous backup or encrypted state lost", err)
	}
	if _, err := sqlitestore.CheckFile(ctx, filepath.Join(b, BeforeImport)); err != nil {
		t.Fatal(err)
	}
}

func TestLibraryRejectsNewerSettingsAndWrongTarget(t *testing.T) {
	ctx := t.Context()
	source, dest := t.TempDir(), t.TempDir()
	future := settings.Defaults()
	future.Version++
	makeLibrary(t, source, future)
	makeLibrary(t, dest, settings.Defaults())
	file := filepath.Join(t.TempDir(), "new.voxtlibrary")
	if err := ExportLibrary(ctx, source, file, nil); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, dest, file, false); err == nil {
		t.Fatal("future settings passed validation")
	}
	if err := ExportLibrary(ctx, source, filepath.Join(source, sqlitestore.FileName), nil); err == nil {
		t.Fatal("overwrote current library")
	}
	if _, err := sqlitestore.CheckFile(ctx, filepath.Join(source, sqlitestore.FileName)); err != nil {
		t.Fatal(err)
	}
}

func TestLibraryRejectsLiveSourceAndDestination(t *testing.T) {
	dir, cloud := t.TempDir(), t.TempDir()
	makeLibrary(t, dir, settings.Defaults())
	path := filepath.Join(cloud, "backup.voxtlibrary")
	if err := ExportLibrary(t.Context(), dir, path, nil); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+"-wal", []byte("incomplete"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(t.Context(), dir, path, false); err == nil {
		t.Fatal("staged an incomplete export")
	}
	if err := ExportLibrary(t.Context(), dir, path, nil); err == nil {
		t.Fatal("overwrote a library with its own WAL")
	}
}
