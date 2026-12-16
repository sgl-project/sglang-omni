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
	if err := ExportLibrary(ctx, a, dst); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, b, dst); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, b, dst); err == nil {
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
		if err := StageImport(ctx, b, dst); err != nil {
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
	if err := ExportLibrary(ctx, source, file); err != nil {
		t.Fatal(err)
	}
	if err := StageImport(ctx, dest, file); err == nil {
		t.Fatal("future settings passed validation")
	}
	if err := ExportLibrary(ctx, source, filepath.Join(source, sqlitestore.FileName)); err == nil {
		t.Fatal("overwrote current library")
	}
	if _, err := sqlitestore.CheckFile(ctx, filepath.Join(source, sqlitestore.FileName)); err != nil {
		t.Fatal(err)
	}
}

func TestLibraryReadCreatesNoCloudSidecars(t *testing.T) {
	dir, cloud := t.TempDir(), t.TempDir()
	makeLibrary(t, dir, settings.Defaults())
	path := filepath.Join(cloud, "backup.voxtlibrary")
	if err := ExportLibrary(t.Context(), dir, path); err != nil {
		t.Fatal(err)
	}
	if d, sum, err := ReadLibraryConfiguration(t.Context(), path); err != nil || len(sum) != 32 || len(d.Docs) == 0 {
		t.Fatal(err)
	}
	if entries, err := os.ReadDir(cloud); err != nil || len(entries) != 1 {
		t.Fatalf("extra cloud files: %v %v", entries, err)
	}
	if err := os.WriteFile(path+"-wal", []byte("incomplete"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ReadLibraryConfiguration(t.Context(), path); err == nil {
		t.Fatal("read an incomplete export")
	}
	if err := StageImport(t.Context(), dir, path); err == nil {
		t.Fatal("staged an incomplete export")
	}
	if err := ExportLibrary(t.Context(), dir, path); err == nil {
		t.Fatal("overwrote a library with its own WAL")
	}
}
