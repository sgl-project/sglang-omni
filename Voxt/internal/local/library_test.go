package local

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/conformance"
	fammodels "github.com/hehehai/actnowkit/models"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models/modelstest"
)

type fakeProvider struct{ asr.FileTranscriber }

// openModels is a Manager over a temporary family library ($HUB) with
// the models ids installed.
func openModels(t *testing.T, ids ...string) (*models.Manager, string) {
	t.Helper()
	fx := conformance.New(t)
	if err := modelstest.Seed(fx.Hub, ids...); err != nil {
		t.Fatal(err)
	}
	m := models.Open(models.Options{Store: fx.Peer("dev.hehehai.voxtnew")})
	t.Cleanup(m.Close)
	return m, fx.Hub
}

// snapshot is where model id is installed under hub.
func snapshot(hub, id string) string {
	m, _ := models.Lookup(id)
	return models.SnapshotDir(hub, m, "")
}

func skipWindowsSymlink(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" {
		// TODO(W1): Fall back to hard links or copies for the HF-style model cache.
		t.Skip("Windows symlink privilege is required for HF-style model cache fixtures")
	}
}

func TestLibrary(t *testing.T) {
	skipWindowsSymlink(t)
	models.UseSystem("darwin")
	t.Cleanup(func() { models.UseSystem(runtime.GOOS) })
	m, hub := openModels(t, models.ASRFast, models.VADSilero, models.LLMTranslate, models.LLMFast, models.ANECohereNano)
	name := func(id string) string { return "name of " + id }
	var s Services = NewLibrary(m, Openers{}, name)

	// The Neural Engine model is installed but is not listed for any feature.
	if l := s.Installed(ASR); len(l) != 1 || l[0].ID != models.ASRFast || l[0].Name != "name of asr.fast" || !l[0].Stream {
		t.Errorf("asr %+v", l)
	}
	// The local language models are retired (Voxt's are remote): on disk,
	// they are neither offered nor opened.
	if llms := s.Installed(LLM); len(llms) != 0 {
		t.Fatalf("llm %+v", llms)
	}
	// The Models page asks this dozens of times a frame (usedBy): it reads
	// the catalogue in place, no copy of it per call.
	if n := testing.AllocsPerRun(10, func() { s.Installed(LLM) }); n != 0 {
		t.Errorf("Installed(LLM) allocates %v times a call, want 0", n)
	}
	llms := []Model{{ID: "all"}, {ID: "translator", Features: []string{"translate"}}}
	if got := ForFeature(llms, "rewrite"); len(got) != 1 || got[0].ID != "all" {
		t.Errorf("rewrite %+v", got)
	}
	if got := ForFeature(llms, "translate"); len(got) != 2 {
		t.Errorf("translate %+v", got)
	}

	// No runtime: a clear error, not "not installed".
	_, _, err := s.ASR(context.Background(), "")
	if !errors.Is(err, ErrNoRuntime) || errors.Is(err, ErrNotInstalled) {
		t.Errorf("asr without runtime: %v", err)
	}
	if _, _, err := s.LLM(context.Background(), models.LLMFast); !errors.Is(err, ErrNotInstalled) {
		t.Errorf("a retired llm: %v", err)
	}

	// With openers: the installed folder.
	var opened []string
	lib := NewLibrary(m, Openers{
		ASR: func(_ context.Context, id, dir string) (asr.Provider, error) {
			opened = append(opened, id+" "+dir)
			return fakeProvider{}, nil
		},
		LLM: func(_ context.Context, id, dir string) (Chat, error) {
			opened = append(opened, id+" "+dir)
			return nil, errors.New("boom")
		},
	}, nil)
	p, mod, err := lib.ASR(context.Background(), models.ASRAccurate) // not installed: the first
	if err != nil || p == nil || mod.ID != models.ASRFast || mod.Name != models.ASRFast {
		t.Errorf("asr %v %+v %v", p, mod, err)
	}
	if _, _, err := lib.LLM(context.Background(), models.LLMTranslate); !errors.Is(err, ErrNotInstalled) {
		t.Errorf("llm %v", err)
	}
	// The runtimes load the snapshot: $HUB/models--<owner>--<name>/snapshots/<commit>.
	want := []string{models.ASRFast + " " + snapshot(hub, models.ASRFast)}
	if len(opened) != 1 || opened[0] != want[0] {
		t.Errorf("opened %q, want %q", opened, want)
	}
	if !strings.Contains(filepath.ToSlash(want[0]), "/models--mlx-community--Qwen3-ASR-0.6B-4bit/snapshots/313d850181767edf09f00a9c289becca70e58cd0") {
		t.Errorf("snapshot %s", want[0])
	}
	if lib.Dir(models.VADSilero) != snapshot(hub, models.VADSilero) || lib.Dir(models.ASRAccurate) != "" {
		t.Error("Dir")
	}
	// Opening claimed them for VoxtNew (another app's would stay with it).
	for _, id := range []string{models.ASRFast, models.VADSilero} {
		if !m.Status(id).Mine {
			t.Errorf("%s not claimed", id)
		}
	}

	// Nothing installed.
	none, _ := openModels(t)
	empty := NewLibrary(none, Openers{}, nil)
	if _, _, err := empty.ASR(context.Background(), ""); !errors.Is(err, ErrNotInstalled) {
		t.Errorf("empty: %v", err)
	}
}

// TestLibraryDelete: the runtime unloads a model before its files go.
// A speech model brought from the previous Voxt is here without Silero
// (its folders have none), so its long recordings found no pauses to cut
// at and nothing gated its silence. Opening it asks the Hub for Silero;
// one that has Silero asks for nothing.
func TestLibraryFetchesMissingVAD(t *testing.T) {
	asked := make(chan string, 64)
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case asked <- r.URL.Path:
		default:
		}
		http.Error(w, "no Hub in this test", http.StatusServiceUnavailable)
	}))
	t.Cleanup(hub.Close)
	open := func(ids ...string) (*Library, *models.Manager) {
		fx := conformance.New(t)
		if err := modelstest.Seed(fx.Hub, ids...); err != nil {
			t.Fatal(err)
		}
		m := models.Open(models.Options{
			Store: fx.Peer("dev.hehehai.voxtnew"), ReserveBytes: -1,
			Network: models.Network{Endpoints: []string{hub.URL}, Client: hub.Client()},
		})
		t.Cleanup(m.Close)
		return NewLibrary(m, Openers{ASR: func(context.Context, string, string) (asr.Provider, error) {
			return fakeProvider{}, nil
		}}, nil), m
	}

	whole, m := open(models.ASRFast, models.VADSilero)
	if _, _, err := whole.ASR(context.Background(), models.ASRFast); err != nil {
		t.Fatal(err)
	}
	if s := m.Status(models.VADSilero); s.Downloading || s.Err != nil || len(asked) != 0 {
		t.Fatalf("with Silero installed: status %+v, %d requests", s, len(asked))
	}

	brought, _ := open(models.ASRFast)
	if _, _, err := brought.ASR(context.Background(), models.ASRFast); err != nil {
		t.Fatalf("the model opens without its VAD: %v", err)
	}
	select {
	case path := <-asked:
		if !strings.Contains(path, "silero-vad-v6") {
			t.Fatalf("asked the Hub for %s, want Silero", path)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("opening a speech model without Silero did not ask the Hub for it")
	}
}

func TestLibraryDelete(t *testing.T) {
	skipWindowsSymlink(t)
	m, _ := openModels(t, models.ASRFast)
	var unloaded []string
	lib := NewLibrary(m, Openers{Unload: func(id string) {
		if !m.Installed(id) {
			t.Error("unloaded after the delete")
		}
		unloaded = append(unloaded, id)
	}}, nil)
	if _, err := lib.Delete(context.Background(), models.ASRFast, fammodels.ThisApp); err != nil {
		t.Fatal(err)
	}
	if len(unloaded) != 1 || unloaded[0] != models.ASRFast || m.Installed(models.ASRFast) {
		t.Errorf("unloaded %q, installed %v", unloaded, m.Installed(models.ASRFast))
	}
	if _, err := NewLibrary(m, Openers{}, nil).Delete(context.Background(), models.ASRFast, fammodels.ThisApp); err != nil {
		t.Errorf("no Unload: %v", err)
	}
}
