package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/hehehai/actnowkit/hfhub"
	fammodels "github.com/hehehai/actnowkit/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models/modelstest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// seedModels installs the models ids (files of their sizes, no bytes)
// and opens a's models again over them, as a start would.
func seedModels(t *testing.T, a *app, ids ...string) {
	t.Helper()
	if err := modelstest.Seed(a.models.Hub(), ids...); err != nil {
		t.Fatal(err)
	}
	reopenModels(a)
}

// reopenModels reads the models on disk again, with the environment's
// options (HF_ENDPOINT).
func reopenModels(a *app) {
	a.models.Close()
	a.models, a.local, a.modelStatus = nil, nil, nil
	a.openModels()
}

func TestModelsPage(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate(modelsPath)
	frames(tt)
	frames(tt)
	texts := tt.Texts()
	localModelTexts := texts
	if online := slices.Index(texts, "Online services"); online >= 0 {
		localModelTexts = texts[:online]
	}
	for _, model := range []string{"Qwen3-ASR 1.7B (8bit)", "Whisper Large v3 Turbo"} {
		if slices.Index(texts, model) < 0 {
			t.Errorf("no %s: %q", model, texts)
		}
	}
	for _, s := range []string{"LLM", "Qwen3-ASR 1.7B (8bit)", "Qwen3-ASR 0.6B (4bit)", "2.5 GB download"} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, tt.Texts())
		}
	}
	for _, s := range []string{"3 models", "Local", "Accurate", "Supports your main language",
		"30 languages and 22 Chinese dialects, including Chinese, English, Cantonese, Japanese and Korean"} {
		if has(tt, s) {
			t.Errorf("extra model row content %q in %q", s, tt.Texts())
		}
	}
	if slices.Contains(localModelTexts, "Realtime") {
		t.Errorf("extra local model tag in %q", localModelTexts)
	}
	if has(tt, "Silero VAD v6") || has(tt, "Installed") || has(tt, "Qwen3.5 4B OptiQ (4bit)") || has(tt, "Language models no longer used") || has(tt, "Speed-up model") {
		t.Error("the VAD, a language model or a draft is listed, or a model is installed")
	}

	// Installed models: the page (a speech model's draft with it), the
	// features' choices. A language model Voxt 2.0 downloaded is retired:
	// listed, to be deleted, and offered to no feature.
	seedModels(t, a, models.ASRFast, models.VADSilero, models.LLMTranslate)
	if !has(tt, "Installed") || !has(tt, "712.8 MB on disk") ||
		!has(tt, "Language models no longer used") || !has(tt, "Hy-MT2 1.8B (Q4_K_M)") ||
		has(tt, "Speed-up model") {
		t.Errorf("installed: %q", tt.Texts())
	}
	for _, s := range []string{"3 models · 1 installed"} {
		if has(tt, s) {
			t.Errorf("extra installed model row content %q in %q", s, tt.Texts())
		}
	}
	if slices.Contains(tt.Texts(), "Faster transcription") {
		t.Errorf("old draft title in %q", tt.Texts())
	}
	if m, ok := a.featureModel(local.ASR, hotkey.Transcribe); !ok || m.ID != models.ASRFast || m.Name != "Qwen3-ASR 0.6B (4bit)" {
		t.Errorf("transcribe's speech model %+v", m)
	}
	if m, ok := a.featureModel(local.LLM, hotkey.Translate); ok {
		t.Errorf("translate uses a retired model: %+v", m)
	}
	a.navigate("/settings/translate")
	if !has(tt, "Translate needs an LLM service") || has(tt, "Automatic (now: Hy-MT2 1.8B (Q4_K_M))") {
		t.Errorf("translate: %q", tt.Texts())
	}

	// Deleting asks first.
	a.navigate("/home")
	a.navigate(modelsPath)
	frames(tt)
	a.modelOpen = models.ASRFast
	scrollSettingsToText(tt, "Delete Qwen3-ASR 0.6B (4bit)…")
	clickControl(t, tt, "Delete Qwen3-ASR 0.6B (4bit)…")
	if !has(tt, "Delete Qwen3-ASR 0.6B (4bit)?") || !has(tt, "This frees 712.8 MB. You can download it again later.") {
		t.Fatalf("no confirmation: %q", tt.Texts())
	}
	click(t, tt, "Delete Qwen3-ASR 0.6B (4bit)")
	if a.models.Installed(models.ASRFast) || a.modelStatus[models.ASRFast].Installed {
		t.Error("still installed")
	}
	if fast, _ := models.Lookup(models.ASRFast); models.Installed(a.models.Hub(), fast) != "" {
		t.Error("the snapshot stayed")
	}
	if len(a.installed(local.ASR)) != 0 || a.notes == nil {
		t.Error("installed list")
	}
}

// TestModelEntryPointsShareModelsPage: every way into speech or language
// model settings opens the same settings state and card page. The renderer
// itself is kept single by TestUnifiedModelPageRequirement.
func TestModelEntryPointsShareModelsPage(t *testing.T) {
	command := func(id string) func(*app) {
		return func(a *app) {
			for _, candidate := range a.commands() {
				if candidate.id == id {
					candidate.run()
					return
				}
			}
			t.Errorf("command %q is not registered", id)
		}
	}
	for _, tc := range []struct {
		name string
		open func(*app)
		want string
	}{
		{"settings models", func(a *app) { a.navigate(modelsPath) }, modelsPath},
		{"settings language models", func(a *app) { a.navigate(remotePath) }, remotePath},
		{"legacy speech models route", func(a *app) { a.navigate("/models") }, modelsPath},
		{"legacy language models route", func(a *app) { a.navigate("/language-models") }, remotePath},
		{"speech models deep link", func(a *app) { a.openURL("voxtnew://models") }, modelsPath},
		{"language models deep link", func(a *app) { a.openURL("voxtnew://language-models") }, remotePath},
		{"home speech models", func(a *app) { a.fixHomeReadiness(homeFixSpeechModels) }, modelsPath},
		{"home language models", func(a *app) { a.fixHomeReadiness(homeFixLanguageModels) }, remotePath},
		{"feature speech models", (*app).openFeatureSpeechModels, modelsPath},
		{"feature language models", (*app).openFeatureLanguageModels, remotePath},
		{"onboarding speech models", func(a *app) { a.openOnboarding(); a.obLeave(modelsPath) }, modelsPath},
		{"onboarding language models", func(a *app) { a.openOnboarding(); a.obLeave(remotePath) }, remotePath},
		{"menu speech models", command("go/models"), modelsPath},
		{"menu language models", command("go/language-models"), remotePath},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tc.open(a)
			frames(tt)
			if got := a.shownPath(); got != tc.want {
				t.Fatalf("opened %s, want the shared models page at %s", got, tc.want)
			}
			state := a.settingsDialogModel(time.Now())
			if !state.Open || state.Models == nil {
				t.Fatalf("entry did not build the shared Models state: %+v", state)
			}
		})
	}
}

// TestModelsPageDraftAlone: a draft on disk without its speech model
// (the model deleted first) keeps its row, so it can be deleted too; so
// does a draft still downloading.
func TestModelsPageDraftAlone(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	seedModels(t, a, models.ASRFastDraft)
	a.navigate(modelsPath)
	a.modelOpen = models.ASRFast
	frames(tt)
	if !has(tt, "Speed-up model") || !has(tt, "262.5 MB on disk") || has(tt, "712.8 MB on disk") {
		t.Fatalf("the draft alone: %q", tt.Texts())
	}
	scrollSettingsToText(tt, "Delete Qwen3-ASR 0.6B DFlash draft…")
	clickControl(t, tt, "Delete Qwen3-ASR 0.6B DFlash draft…")
	clickControl(t, tt, "Delete Qwen3-ASR 0.6B DFlash draft")
	if has(tt, "Speed-up model") || a.models.Installed(models.ASRFastDraft) {
		t.Errorf("after the delete: %q", tt.Texts())
	}
	draft, _ := models.Lookup(models.ASRFastDraft)
	a.modelStatus[models.ASRFastDraft] = models.Status{Downloading: true, Done: draft.Size() / 4, Total: draft.Size()}
	a.navigate("/home")
	a.navigate(modelsPath)
	frames(tt)
	if !has(tt, "Speed-up model") || !has(tt, "Cancel") {
		t.Errorf("downloading: %q", tt.Texts())
	}
}

// TestModelsPageSystemDictation: System dictation's row says it is
// built in; once a speech
// model is downloaded, Automatic moves the features to that one.
func TestModelsPageSystemDictation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("System dictation is macOS's: Windows has no recognizer Voxt can use (docs/windows-packaging.md)")
	}
	a, fs, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	a.dictation.SetHelper(fs) // as helperChanged does for a helper with speech.*
	a.navigate(modelsPath)
	frames(tt)
	if !has(tt, "System dictation") || !has(tt, "Built into macOS") {
		t.Fatalf("no dictation row: %q", tt.Texts())
	}
	seedModels(t, a, models.ASRFast, models.VADSilero)
	a.dictation.SetHelper(fs) // seedModels made the services anew
	if m, _ := a.featureModel(local.ASR, hotkey.Transcribe); m.ID != models.ASRFast || !has(tt, "System dictation") {
		t.Errorf("after a download: transcribe uses %s, controls %q, %q", m.ID, tt.AccessLabels(), tt.Texts())
	}
}

// TestHideModel: a model hidden in the settings file (models.hidden) is
// left out of the features' menus, unless one uses it, and stays in the
// list, which has no Hide.
func TestHideModel(t *testing.T) {
	a, fs, tt := newTestApp(t)
	seedModels(t, a, models.ASRFast, models.VADSilero)
	a.dictation.SetHelper(fs) // System dictation after the speech model: not in use
	systemDictation := uitext.ModelName(dictation.ModelID)
	offered := func() bool {
		t.Helper()
		a.navigate("/settings/transcribe")
		scrollSettingsToText(tt, "Speech model for Transcribe")
		clickControl(t, tt, "Speech model for Transcribe")
		texts := tt.Texts()
		tt.Key(0, ui.KeyEscape)
		frames(tt)
		return slices.Contains(texts, systemDictation)
	}
	if !offered() {
		t.Fatalf("System dictation is not offered: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Models.Hidden = []string{dictation.ModelID} })
	if offered() {
		t.Error("the menu offers a hidden model")
	}
	a.navigate(modelsPath)
	frames(tt)
	if !has(tt, systemDictation) || slices.ContainsFunc(tt.AccessLabels(), func(l string) bool { return strings.HasPrefix(l, "Hide ") }) {
		t.Errorf("the list lacks the model, or has a Hide: %q", tt.AccessLabels())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.ASR = dictation.ModelID })
	if !offered() {
		t.Error("the hidden model in use is not offered")
	}
}

// TestModelDownloadStates: a download in progress (Cancel), stopped
// (Resume), failed (Try again), against a fake Hub.
func TestModelDownloadStates(t *testing.T) {
	release := make(chan struct{})
	var mode atomic.Value // "hold" | "missing"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if mode.Load() == "missing" {
			http.Error(w, `{"error":"Repository not found"}`, http.StatusNotFound)
			return
		}
		if rest, ok := strings.CutPrefix(r.URL.Path, "/api/models/"); ok {
			repo, _, _ := strings.Cut(rest, "/revision/")
			fakeModelInfo(w, repo)
			return
		}
		if r.Header.Get("Range") != "" && !strings.HasPrefix(r.Header.Get("Range"), "bytes=0-") {
			select { // the other parts never come either
			case <-release:
			case <-r.Context().Done():
			}
			return
		}
		size := fakeFileSize(r.URL.Path)
		if rg := r.Header.Get("Range"); rg != "" { // the first part
			var from, to int64
			fmt.Sscanf(rg, "bytes=%d-%d", &from, &to)
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, to, size))
			w.Header().Set("Content-Length", fmt.Sprint(to-from+1))
			w.WriteHeader(http.StatusPartialContent)
		} else {
			w.Header().Set("Content-Length", fmt.Sprint(size))
			w.WriteHeader(http.StatusOK)
		}
		w.Write([]byte(strings.Repeat("x", 100))) // less than any file: the rest never comes
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)
	t.Setenv("HF_ENDPOINT", srv.URL)
	reserve := modelsReserve
	modelsReserve = -1 // no free-space check
	defer func() { modelsReserve = reserve }()
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	drain := queuePosts(a)
	reopenModels(a)
	seedModels(t, a, models.VADSilero) // the speech models' voice detection: only the model downloads
	a.navigate(modelsPath)
	frames(tt)

	mode.Store("hold")
	a.modelOpen = models.ASRFast
	scrollSettingsToText(tt, "Download Qwen3-ASR 0.6B (4bit)")
	clickControl(t, tt, "Download Qwen3-ASR 0.6B (4bit)")
	deadline := time.Now().Add(5 * time.Second)
	for !(has(tt, "Downloading: ") && partialBytes(a, models.ASRFast) > 0) && time.Now().Before(deadline) { // bytes came: a cancel keeps them
		drain()
	}
	if !has(tt, "Cancel") || !a.modelStatus[models.ASRFast].Downloading {
		t.Fatalf("downloading: %+v %+v %q", a.modelStatus[models.ASRFast], a.models.Status(models.ASRFast), tt.Texts()[25:])
	}
	scrollSettingsToText(tt, "Cancel downloading Qwen3-ASR 0.6B (4bit)")
	clickControl(t, tt, "Cancel downloading Qwen3-ASR 0.6B (4bit)")
	drain()
	st := a.modelStatus[models.ASRFast]
	if st.Downloading || st.Done == 0 || st.Err != nil || !has(tt, "Resume") || !has(tt, "Stopped: ") {
		t.Fatalf("stopped: %+v %q", st, tt.Texts())
	}

	// A failure: what the card says, and Try again.
	mode.Store("missing")
	a.modelOpen = models.ASRAccurate
	scrollSettingsToText(tt, "Download Qwen3-ASR 1.7B (8bit)")
	clickControl(t, tt, "Download Qwen3-ASR 1.7B (8bit)")
	deadline = time.Now().Add(5 * time.Second)
	for !has(tt, "The download server does not have this model.") && time.Now().Before(deadline) {
		drain()
	}
	if !has(tt, "The download server does not have this model.") || !has(tt, "Try again") {
		t.Fatalf("failed: %q", tt.Texts())
	}

	// Deleting what a stopped download kept.
	a.modelOpen = models.ASRFast
	scrollSettingsToText(tt, "Delete the partial download of Qwen3-ASR 0.6B (4bit)")
	clickControl(t, tt, "Delete the partial download of Qwen3-ASR 0.6B (4bit)")
	drain()
	if st := a.modelStatus[models.ASRFast]; st.Done != 0 || has(tt, "Resume") {
		t.Errorf("kept: %+v", st)
	}
}

// partialBytes are the bytes of model id's unfinished downloads on disk.
func partialBytes(a *app, id string) int64 {
	m, _ := models.Lookup(id)
	var n int64
	incomplete, _ := filepath.Glob(filepath.Join(fammodels.RepoDir(a.models.Hub(), m.Repo), "blobs", "*.incomplete"))
	for _, f := range incomplete {
		if fi, err := os.Stat(f); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// fakeModelInfo answers the Hub's model info for a catalogue repo, at
// its pinned commit (hfhub plans a download with it).
func fakeModelInfo(w http.ResponseWriter, repo string) {
	type lfs struct {
		SHA256 string `json:"sha256"`
		Size   int64  `json:"size"`
	}
	type sibling struct {
		Path   string `json:"rfilename"`
		Size   int64  `json:"size"`
		BlobID string `json:"blobId"`
		LFS    *lfs   `json:"lfs,omitempty"`
	}
	for _, m := range models.Catalog() {
		if m.Repo != repo {
			continue
		}
		var sib []sibling
		for i, f := range m.Files {
			x := sibling{Path: f.Path, Size: f.Size, BlobID: fmt.Sprintf("%040x", i+1)}
			if f.LFS {
				x.LFS = &lfs{SHA256: f.SHA256, Size: f.Size}
			}
			sib = append(sib, x)
		}
		json.NewEncoder(w).Encode(map[string]any{"id": repo, "sha": m.Revision, "siblings": sib})
		return
	}
	http.NotFound(w, nil)
}

// fakeFileSize is the size of the catalogue's file at a Hub path
// (/<owner>/<name>/resolve/<rev>/<path>).
func fakeFileSize(p string) int64 {
	parts := strings.SplitN(strings.TrimPrefix(p, "/"), "/", 5)
	if len(parts) < 5 {
		return 0
	}
	for _, m := range models.Catalog() {
		if m.Repo == parts[0]+"/"+parts[1] {
			for _, f := range m.Files {
				if f.Path == parts[4] {
					return f.Size
				}
			}
		}
	}
	return 0
}

// modelShots saves the Speech models page with a model of each state
// (TestSnapshots): installed (one shared with another ActNow app),
// downloading (waiting for a file another app downloads), a draft
// downloading, stopped, failed, another app's model VoxtNew can use; the family's states
// (downloading elsewhere, deleted elsewhere); the delete dialog of a
// shared model, the Network dialog; and Settings → Storage with the
// model folder and Erase everything keeping a shared model.
func modelShots(t *testing.T, a *app, tt *ui.Tester, save func(string)) {
	seedModels(t, a, models.ASRAccurate, models.VADSilero, models.LLMTranslate)
	qwen, _ := models.Lookup(models.LLMQwen3)
	if err := modelstest.SeedModel(a.models.Hub(), qwen); err != nil {
		t.Fatal(err)
	}
	useModels(t, a, models.ASRAccurate, models.VADSilero, models.LLMTranslate)
	claimFor(t, a, audioSmithID, models.ASRAccurate, models.VADSilero)
	claimFor(t, a, dictaID, models.LLMQwen3)
	// Both installed: the shared settings speak of the family.
	addPeer(t, a, audioSmithID, nil)
	addPeer(t, a, dictaID, nil)
	a.familyFound(a.fam.Discover())
	fast, _ := models.Lookup(models.ASRFast)
	balanced, _ := models.Lookup(models.LLMBalanced)
	a.modelStatus[models.ASRFast] = models.Status{Done: fast.Size() / 3, Total: fast.Size()}
	a.modelStatus[models.LLMBalanced] = models.Status{Downloading: true, Done: balanced.Size() * 2 / 5, Total: balanced.Size(), WaitingFor: dictaID}
	a.modelStatus[models.LLMFast] = models.Status{Total: 1, Err: fmt.Errorf("needs 1.7 GB: %w", hfhub.ErrDiskSpace)}
	draft, _ := models.Lookup(models.ASRAccurateDraft) // its bar under the row's text
	a.modelStatus[models.ASRAccurateDraft] = models.Status{Downloading: true, Done: draft.Size() / 2, Total: draft.Size()}
	a.navigate(modelsPath)
	frames(tt)
	// Two of them loaded (models_memory.go), as a session leaves them.
	a.modelMem = map[string]int64{models.ASRAccurate: 2_469_606_195, models.LLMTranslate: 1_234_173_952}
	save("models-states")
	scrollSettingsToText(tt, i18n.T("Language models no longer used"))
	save("models-states-language")
	// The family's states: another app downloads one, another deleted one.
	a.modelStatus[models.ASRFast] = models.Status{Elsewhere: audioSmithID, Done: fast.Size() / 4}
	a.modelStatus[models.LLMFast] = models.Status{DeletedBy: dictaID}
	a.navigate("/home")
	a.navigate(modelsPath)
	frames(tt)
	save("models-family")
	scrollSettingsToText(tt, uitext.ModelName(models.LLMFast))
	save("models-family-language") // deleted elsewhere, another app's model to use
	a.askDeleteModel(models.ASRAccurate)
	save("models-delete-shared")
	sd := *a.modelShared
	sd.forAll = true
	a.modelShared = &sd
	save("models-delete-all")
	a.modelShared = nil
	a.updateSettings(func(s *settings.Settings) {
		s.Family.Follow = map[string]bool{actnow.KeyProxy: false}
		s.Family.Conflicts = []string{actnow.KeyProxy}
		s.Network.Proxy = "http://127.0.0.1:7890"
	})
	a.openNetwork()
	save("models-network")
	a.netOpen = false
	a.updateSettings(func(s *settings.Settings) { s.Family = settings.Family{}; s.Network = settings.Network{} })
	a.stReport = nil // measured again
	a.navigate("/settings/storage")
	frames(tt)
	pinStorage(a)
	save("settings-storage-models")
	a.askErase()
	a.resetText = "DELETE"
	save("settings-storage-erase")
	a.resetAsk = ""
	a.settingsOpen = false
	// The page as it was: the setup guide's shots show it behind them.
	a.navigate("/home")
	a.navigate(modelsPath)
	frames(tt)
	frames(tt)
	scrollSettingsToText(tt, uitext.ModelName(models.LLMFast))
}

// TestModelsPageFaster (#3873): a downloaded draft is used, with no switch
// on the page; models.faster in the settings file turns it off and on.
func TestModelsPageFaster(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	seedModels(t, a, models.ASRFast, models.ASRFastDraft)
	a.navigate(modelsPath)
	a.modelOpen = models.ASRFast
	frames(tt)
	if !has(tt, "Speed-up model") || !has(tt, "262.5 MB on disk") || tt.HasText("Faster transcription") {
		t.Fatalf("the draft's row: %q", tt.Texts())
	}
	for _, c := range []struct {
		faster map[string]bool
		used   bool
	}{{nil, true}, {map[string]bool{models.ASRFast: false}, false}, {map[string]bool{models.ASRFast: true}, true}} {
		a.updateSettings(func(s *settings.Settings) { s.Models.Faster = c.faster })
		if used := a.omniDraft(models.ASRFast) != ""; used != c.used {
			t.Errorf("faster %v: draft used %v", c.faster, used)
		}
	}
}

func TestModelsPageWhisperDraft(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	seedModels(t, a, models.ASRWhisperLarge, models.AuxWhisperLarge)
	a.navigate(modelsPath)
	frames(tt)
	a.modelOpen = models.ASRWhisperLarge
	frames(tt)
	if !tt.HasText("Download Whisper Large v3 Distil draft") {
		t.Fatalf("Whisper draft download missing: %q", tt.Texts())
	}
}

// TestModelCardsLineUp: a single model's size starts at the card's edge,
// as System dictation's and family rows' sizes do. Name wrapping and its x
// position vary with runner font metrics, so the size line is the stable
// layout oracle; the 28 DIP single-row name shift still needs visual review.
// Rendering one row per card keeps duplicate size strings unambiguous.
func TestModelCardsLineUp(t *testing.T) {
	for _, loc := range []string{"en", "zh-Hans"} {
		for _, w := range []int{windowWidth, windowMinWidth} {
			a, fs, tt := newTestApp(t)
			i18n.SetLocale(loc)
			t.Cleanup(func() { i18n.SetLocale("en") })
			tt.SetSize(w, 6000)
			a.dictation.SetHelper(fs)
			a.navigate(modelsPath)
			frames(tt)
			frames(tt)
			view := a.modelsPageModel()
			cards := map[string]modelCardViewState{}
			addCard := func(card modelCardViewState) {
				for _, row := range card.Rows {
					scoped := card
					scoped.Rows = []modelRowViewState{row}
					cards[row.ID] = scoped
				}
			}
			for _, card := range append(append(append([]modelCardViewState{}, view.ASR...), view.LLM...), view.Hidden...) {
				addCard(card)
			}
			if view.Dictation != nil {
				addCard(*view.Dictation)
			}
			ids := []string{dictation.ModelID}
			for _, m := range models.Catalog() {
				if (m.Kind == models.ASR || m.Kind == models.LLM) && a.modelShown(m) {
					ids = append(ids, m.ID)
				}
			}
			var x0 float32
			for i, id := range ids {
				scoped, ok := cards[id]
				if m, _ := models.Lookup(id); !ok && m.NeuralEngine() {
					continue // one row stands for them
				}
				if _, ok := tt.Find(uitext.ModelName(id)); !ok {
					t.Fatalf("%s %d wide: no name for %s in %q", loc, w, id, firstTexts(tt))
				}
				if !ok {
					t.Fatalf("%s %d wide: no card for %s", loc, w, id)
				}
				rowTester := ui.NewTester(func(c *ui.Context) {
					pageColumn(c).Children(func() { modelCard(c, scoped, nil, &modelsLocalUI{}) })
				}, w, 500)
				frames(rowTester)
				r, ok := rowTester.Find(uitext.ModelName(id))
				if !ok {
					t.Fatalf("%s %d wide: no size for %s in %q", loc, w, id, rowTester.Texts())
				}
				if i == 0 {
					x0 = r.X
					continue
				}
				if d := r.X - x0; d < -1 || d > 1 {
					t.Errorf("%s %d wide: %s's size at x %.0f, System dictation's at %.0f", loc, w, id, r.X, x0)
				}
			}
		}
	}
}

// TestModelCardsManualTestDoc keeps the manual checks on the simplified rows
// and sends language and family guidance to their rendered hover targets.
func TestModelCardsManualTestDoc(t *testing.T) {
	doc, err := os.ReadFile("docs/manual-test.md")
	if err != nil {
		t.Fatal(err)
	}
	text := string(doc)
	_, rows, ok := strings.Cut(text, "**1.5 本地模型页**")
	if !ok {
		t.Fatal("manual test 1.5 is missing")
	}
	rows, _, _ = strings.Cut(rows, "**1.5b ")
	for _, want := range []string{"名字的悬停提示写支持的语言", "没装的是“需下载 x”，装好的是“已安装”和“占用 x”"} {
		if !strings.Contains(rows, want) {
			t.Errorf("manual test 1.5 lacks %q", want)
		}
	}
	for _, stale := range []string{"擅长什么", "语言（地球图标）"} {
		if strings.Contains(rows, stale) {
			t.Errorf("manual test 1.5 still expects removed row content %q", stale)
		}
	}

	_, family, ok := strings.Cut(text, "**1.5b ")
	if !ok {
		t.Fatal("manual test 1.5b is missing")
	}
	family, _, _ = strings.Cut(family, "**1.6 ")
	for _, want := range []string{"大小的悬停提示写“与 AudioSmith 共用”", "大小的悬停提示写“由 Dicta 安装”", "大小的悬停提示写“正在由 AudioSmith 下载…”"} {
		if !strings.Contains(family, want) {
			t.Errorf("manual test 1.5b lacks size-hover guidance %q", want)
		}
	}
	for _, stale := range []string{"卡片写“与 AudioSmith 共用”", "卡片写“正在由 AudioSmith 下载…”"} {
		if strings.Contains(family, stale) {
			t.Errorf("manual test 1.5b still expects visible family text %q", stale)
		}
	}
}

// TestSpeechContextNoteWithoutTaker: with Cohere Transcribe, which takes
// no context, as every feature's speech model, the Speech context says so
// and keeps its field; one feature on
// Qwen3-ASR drops the note (#4067). MOSS takes the dictionary since #4418.
func TestSpeechContextNoteWithoutTaker(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedModels(t, a, models.ASRCohere, models.ASRAccurate, models.VADSilero)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.ASR, s.Features.Translate.ASR, s.Features.Rewrite.ASR = models.ASRCohere, models.ASRCohere, models.ASRCohere
	})
	a.navigate("/settings/how-it-works")
	frames(tt)
	const note = "The speech models in use don’t take it"
	if !has(tt, note) {
		t.Errorf("Cohere everywhere: no note: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.ASR = models.ASRAccurate })
	frames(tt)
	if has(tt, note) {
		t.Errorf("Rewrite on Qwen3-ASR still has the note: %q", tt.Texts())
	}
}

// TestModelNotBuiltHidden: a local model the platform's runtime does not
// serve (Windows: all but Qwen3-ASR and Silero) is not listed.
func TestModelNotBuiltHidden(t *testing.T) {
	t.Cleanup(func() { omniRuns = func(string) bool { return true } })
	omniRuns = func(id string) bool { return id != models.ASRWhisperTurbo }
	whisper, _ := models.Lookup(models.ASRWhisperTurbo)
	qwen, _ := models.Lookup(models.ASRFast)
	if modelShown(whisper, models.Status{}) || !modelShown(qwen, models.Status{}) {
		t.Error("Whisper listed, or Qwen3-ASR not")
	}
}
