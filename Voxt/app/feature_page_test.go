package main

import (
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// trTester is the test app on the Transcribe page, in a window tall
// enough to show all of it.
func trTester(t *testing.T) (*app, *ui.Tester) {
	t.Helper()
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2800) // the whole page: a click below the window misses
	a.openShortcutFeature("/settings/transcribe")
	frames(tt)
	return a, tt
}

// readyModels installs a speech model and a language model (fakes).
func readyModels(a *app) {
	a.local = readyLocal()
	a.modelStatus[fakeASRModel.ID] = models.Status{Installed: true}
	a.checkModels() // as installing does: the models' card goes
}

func TestFeaturePageModelCache(t *testing.T) {
	a, _, _ := newTestApp(t)
	_ = a.featurePageModel(hotkey.Transcribe)
	first := a.featurePageModel(hotkey.Transcribe)
	second := a.featurePageModel(hotkey.Transcribe)
	if &first.Models.ASR.Options[0] != &second.Models.ASR.Options[0] {
		t.Fatal("stable frame rebuilt the feature page")
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Structure = true })
	changed := a.featurePageModel(hotkey.Transcribe)
	if &first.Models.ASR.Options[0] == &changed.Models.ASR.Options[0] {
		t.Fatal("settings change kept stale feature state")
	}
	again := a.featurePageModel(hotkey.Transcribe)
	settled := a.featurePageModel(hotkey.Transcribe)
	if &again.Models.ASR.Options[0] != &settled.Models.ASR.Options[0] {
		t.Fatal("synchronized settings did not reuse feature state")
	}
	local := a.fui(hotkey.Transcribe)
	local.lang = "Japanese"
	find := a.featurePageModel(hotkey.Transcribe)
	if &settled.Models.ASR.Options[0] == &find.Models.ASR.Options[0] {
		t.Fatal("local change kept stale feature state")
	}
}

type featureCacheLocal struct {
	*fakeLocal
	alternate local.Model
}

func (f *featureCacheLocal) Installed(kind local.Kind) []local.Model {
	models := f.fakeLocal.Installed(kind)
	if kind == local.ASR {
		models = append(models, f.alternate)
	}
	return models
}

func TestFeaturePageModelCacheContent(t *testing.T) {
	a, _, _ := newTestApp(t)
	readyModels(a)
	a.local = &featureCacheLocal{fakeLocal: a.local.(*fakeLocal), alternate: local.Model{Kind: local.ASR, ID: "fixture-unused-speech", Name: "Fixture unused speech model", Stream: true}}
	ready := a.featurePageModel(hotkey.Transcribe)
	if len(ready.Models.ASR.Options) != 3 || ready.Shortcuts.EndWord == nil {
		t.Fatalf("ready model state %+v", ready.Models.ASR)
	}
	a.updateSettings(func(s *settings.Settings) { s.Models.Hidden = []string{"fixture-unused-speech"} })
	hidden := a.featurePageModel(hotkey.Transcribe)
	if len(hidden.Models.ASR.Options) != 2 {
		t.Fatalf("hidden model options %+v", hidden.Models.ASR.Options)
	}
	if hidden.Shortcuts.EndWord == nil {
		t.Fatal("hiding an installed streaming model removed its end-word row")
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	localized := a.featurePageModel(hotkey.Transcribe)
	if localized.Title != "转录" {
		t.Fatalf("locale title %q", localized.Title)
	}
}

func TestTranscribePageRenders(t *testing.T) {
	_, tt := trTester(t)
	for _, s := range []string{
		"Transcribe",
		"Transcribe needs a speech model", "Choose a model…",
		"AI polish", "Speech model", "AI service", "Rules for Transcribe", "Show the full text",
	} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, tt.Texts())
		}
	}
}

func TestTranscribeServicesAndSwitches(t *testing.T) {
	a, tt := trTester(t)
	a.navigate("/settings/transcribe")
	readyModels(a)
	a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: models.LLMFast, Name: "Qwen3.5 2B (4bit)"}}
	frames(tt)
	if has(tt, "No speech model is installed. Install one to transcribe.") {
		t.Error("notice with a model installed")
	}
	click(t, tt, "AI service for Transcribe")
	click(t, tt, "Qwen3.5 2B (4bit)")
	if id := a.lib.settings.Get().Features.Transcribe.LLM; id != models.LLMFast {
		t.Errorf("LLM %q", id)
	}
	click(t, tt, "AI service for Transcribe")
	tt.Key(0, ui.KeyHome) // every feature's menu reads Automatic
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if id := a.lib.settings.Get().Features.Transcribe.LLM; id != "" {
		t.Errorf("LLM %q", id)
	}

	// The switches write back; with Enhance off the layers are greyed.
	a.navigate("/settings/transcribe")
	clickSwitch(t, tt, "Paragraphs and lists")
	if !a.lib.settings.Get().Features.Transcribe.Structure {
		t.Error("structure not saved")
	}
	a.navigate("/settings/transcribe")
	clickSwitch(t, tt, "AI polish")
	if a.lib.settings.Get().Features.Transcribe.Enhance {
		t.Error("enhance not saved")
	}
	if has(tt, "Basic clean-up") || !a.lib.settings.Get().Features.Transcribe.Cleanup {
		t.Fatal("legacy cleanup exposed or changed")
	}
}

// TestFeatureModelControls: each feature manages its speech model where it
// picks one, from the first download through deletion and download progress.
// System dictation does not hide the first download or replace installed or
// configured models' controls. With no speech model installed the download
// is the guide's recommendation, Qwen3-ASR 1.7B (8bit) (#4069).
func TestFeatureModelControls(t *testing.T) {
	a, tt := trTester(t)
	a.local = onlyDictation{&fakeLocal{}}
	const download = "Download Qwen3-ASR 1.7B (8bit)"
	choice := func() modelChoiceViewState { return a.featureModelChoice(hotkey.Transcribe) }
	a.navigate("/settings/transcribe")
	frames(tt)
	if problems := choice().Problems; len(problems) == 0 || problems[0].ModelID != models.ASRAccurate || !slices.Contains(tt.AccessLabels(), download) {
		t.Errorf("no inline download: %+v, %q", problems, tt.AccessLabels())
	}
	seedModels(t, a, models.ASRAccurate, models.VADSilero)
	frames(tt)
	if len(choice().Problems) != 0 || slices.Contains(tt.AccessLabels(), download) {
		t.Fatalf("installed model's controls: %q", tt.AccessLabels())
	}
	m, _ := models.Lookup(models.ASRAccurate)
	a.modelStatus[m.ID] = models.Status{Downloading: true, Done: m.Size() / 2, Total: m.Size()}
	frames(tt)
	if problems := choice().Problems; len(problems) == 0 || problems[0].Progress == nil || !has(tt, "Downloading: ") || !slices.Contains(tt.AccessLabels(), "Cancel downloading Qwen3-ASR 1.7B (8bit)") {
		t.Errorf("download progress: %q", tt.Texts())
	}

	a.local = &featureCacheLocal{fakeLocal: readyLocal(), alternate: local.Model{Kind: local.ASR, ID: dictation.ModelID, Name: "System dictation", Stream: true}}
	if status := a.featureModelStatus(local.ASR, hotkey.Transcribe, dictation.ModelID); status.Model != nil || status.Service != nil {
		t.Errorf("System dictation with an installed catalog model offers another model: %+v", status)
	}
	a.local = onlyDictation{&fakeLocal{}}
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.ASR = []settings.Provider{{ID: "openai"}}
	})
	if status := a.featureModelStatus(local.ASR, hotkey.Transcribe, "openai"); status.Model != nil || status.Service == nil {
		t.Errorf("configured remote speech service lost its controls: %+v", status)
	}
}

// TestFeatureModelRecommendedDownload: a fresh install (System dictation
// only) sees the guide's recommendation beside Transcribe's and
// Translate's pickers, and its inline Download fetches the recommended
// model's catalogue draft too, so Faster transcription is on from the
// first download (#4069).
func TestFeatureModelRecommendedDownload(t *testing.T) {
	countingHub(t)
	a, tt := trTester(t)
	drain := queuePosts(a)
	reopenModels(a)
	a.local = onlyDictation{&fakeLocal{}}
	a.navigate("/settings/transcribe")
	frames(tt)
	if !slices.Contains(tt.AccessLabels(), "Download Qwen3-ASR 1.7B (8bit)") {
		t.Fatalf("Qwen3-ASR 1.7B (8bit) is not recommended: %q", tt.AccessLabels())
	}
	if !has(tt, "Qwen3-ASR 1.7B (8bit), 3.2 GB download") {
		t.Errorf("the size is not the pack's: %q", tt.Texts())
	}
	click(t, tt, "Download Qwen3-ASR 1.7B (8bit)")
	downloadAsked(t, a, drain, models.ASRAccurate)
	downloadAsked(t, a, drain, models.ASRAccurateDraft)
	if s := a.models.Status(models.ASRMoss); s.Err != nil || s.Downloading {
		t.Errorf("MOSS-Transcribe-Diarize downloaded too: %+v", s)
	}
}

// TestFeatureRemoteModelControls: a service a feature uses that is not set
// up says so under the feature's menus, with the way to its dialog.
func TestFeatureRemoteModelControls(t *testing.T) {
	a, tt := trTester(t)
	a.navigate("/settings/transcribe")
	a.updateSettings(func(s *settings.Settings) {
		s.Providers.LLM = []settings.Provider{{ID: "deepseek", Model: "deepseek-chat"}}
		s.Features.Transcribe.LLM = "deepseek"
	})
	a.syncRemote()
	frames(tt)
	if len(a.featureModelChoice(hotkey.Transcribe).Problems) == 0 || !slices.Contains(tt.AccessLabels(), "Edit DeepSeek") {
		t.Fatalf("remote model's controls: %q", tt.AccessLabels())
	}
	click(t, tt, "Edit DeepSeek")
	if !a.provDlg.open || a.provDlg.id != "deepseek" {
		t.Errorf("edit opened %+v", a.provDlg)
	}
}

// TestAutomaticNamesTheModelInUse: the bug was a model menu reading
// "Automatic: X" above "X", two entries nobody could tell apart. The
// Automatic entry says it uses X now, X is listed once, and the
// Translate page's target language reads the same way.
func TestAutomaticNamesTheModelInUse(t *testing.T) {
	a, tt := trTester(t)
	readyModels(a)
	a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: models.LLMFast, Name: "Qwen3.5 2B (4bit)"}}
	check := func(path, menu, name string) {
		t.Helper()
		a.navigate(path)
		frames(tt)
		named := func() (n int) {
			for _, s := range tt.Texts() {
				if s == name {
					n++
				}
			}
			return n
		}
		before := named() // the page names it too
		clickControl(t, tt, menu)
		texts := tt.Texts()
		auto := "Automatic (now: " + name + ")"
		if !slices.Contains(texts, auto) || slices.Contains(texts, "Automatic: "+name) || named() != before+1 {
			t.Errorf("%s: want %q and %q once: %q", menu, auto, name, texts)
		}
		tt.Key(0, ui.KeyEscape)
		frames(tt)
	}
	check("/settings/transcribe", "Speech model for Transcribe", fakeASRModel.Name)
	check("/settings/transcribe", "AI service for Transcribe", fakeLLMModel.Name)
	check("/settings/translate", "Translate into", "Simplified Chinese")
}

// TestAutomaticSpeechLabelUsesLanguageGate: Automatic names the model the
// session will open, not the first installed model the language gate removed.
func TestAutomaticSpeechLabelUsesLanguageGate(t *testing.T) {
	for _, tc := range []struct {
		name, main, wantID, wantName string
	}{
		{"Japanese skips MTD", "ja", models.ASRAccurate, "Qwen3-ASR 1.7B (8bit)"},
		{"Chinese keeps MTD", "zh", models.ASRMoss, "MOSS-Transcribe-Diarize"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.local = &automaticGateLocal{}
			a.prefs.General.MainLanguage = tc.main
			selected, ok := a.featureModel(local.ASR, hotkey.Transcribe)
			if !ok || selected.ID != tc.wantID {
				t.Fatalf("Automatic selected %+v, %v; want %s", selected, ok, tc.wantID)
			}
			state := a.featureModelsModel(hotkey.Transcribe)
			want := "Automatic (now: " + tc.wantName + ")"
			if state.ASR.Value != want || state.ASR.Options[0].Label != want {
				t.Errorf("Automatic label = %q, option = %q; want %q", state.ASR.Value, state.ASR.Options[0].Label, want)
			}
		})
	}

	a, _, _ := newTestApp(t)
	a.local = &automaticGateLocal{}
	a.prefs.General.MainLanguage = "ja"
	a.prefs.Features.Transcribe.ASR = models.ASRMoss
	state := a.featureModelsModel(hotkey.Transcribe)
	if state.ASR.Value != "MOSS-Transcribe-Diarize" {
		t.Errorf("an explicit MTD choice = %q", state.ASR.Value)
	}
	if want := "Automatic (now: Qwen3-ASR 1.7B (8bit))"; state.ASR.Options[0].Label != want {
		t.Errorf("Automatic option after an explicit MTD choice = %q, want %q", state.ASR.Options[0].Label, want)
	}
}

// TestTranscribeEndWord: the word that ends a recording is Off, one of
// Voxt 1.x's words or a typed one; the row shows only while Transcribe's
// speech model streams.
func TestTranscribeEndWord(t *testing.T) {
	a, tt := trTester(t)
	readyModels(a)
	tt.SetSize(windowWidth, 1600)
	a.navigate("/settings/transcribe")
	clickControl(t, tt, "Say a word to stop")
	click(t, tt, "完毕")
	if w := a.lib.settings.Get().Features.EndWord; w != "完毕" {
		t.Fatalf("end word %q", w)
	}
	clickControl(t, tt, "Say a word to stop")
	click(t, tt, "Custom…")
	click(t, tt, "Your word that stops the recording")
	tt.Type(" that's  all ")
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if w := a.lib.settings.Get().Features.EndWord; w != "that's all" {
		t.Fatalf("typed end word %q", w)
	}
	clickControl(t, tt, "Say a word to stop")
	click(t, tt, "Off")
	if w := a.lib.settings.Get().Features.EndWord; w != "" {
		t.Fatalf("end word not off: %q", w)
	}
	a.local.(*fakeLocal).NoStream = true
	if slices.Contains(tt.AccessLabels(), "Say a word to stop") {
		t.Error("the end word shows with a speech model that does not stream")
	}
}

// clickSwitch clicks the switch of the setting row titled title: at
// the row's right end (the switch has the title as its label too, and a
// click on a label finds the title's text first).
func clickSwitch(t *testing.T, tt *ui.Tester, title string) {
	t.Helper()
	frames(tt)
	if err := tt.ClickControl(title); err != nil {
		t.Fatal(err)
	}
	frames(tt)
}

// trySnapshot is a Try session's snapshot in state st.
func trySnapshot(a *app, st session.State) session.Snapshot {
	now := time.Now()
	s := session.Snapshot{Rev: a.sess.Rev + 1, ID: "try-1", Kind: store.KindTranscribe, State: st, Try: true,
		StartedAt: now.Add(-4 * time.Second), HeardAt: now.Add(-3 * time.Second)}
	switch st {
	case session.Recording:
		s.Levels = []float64{0.1, 0.3, 0.6, 0.9, 0.5, 0.2, 0.4, 0.7, 0.3, 0.1}
		s.Partial = "so the meeting moves to Thursday"
	case session.Done:
		s.StoppedAt = now
		s.Raw = "um so the meeting moves to Thursday at three, no, at four"
		s.Result = "The meeting moves to Thursday at four."
		s.ASR = session.Model{Name: "Doubao (Volcengine)"}
		s.LLM = session.Model{Name: "DeepSeek"}
		s.Timings = session.Timings{Audio: 3200 * time.Millisecond, ASR: 800 * time.Millisecond, LLM: 1100 * time.Millisecond, Total: 5300 * time.Millisecond}
	case session.Failed:
		s.Problem = &session.Problem{Code: session.ProblemASR, Err: &asr.Error{Kind: asr.KindServer, Provider: "omni-asr"}}
	}
	return s
}

// TestTranscribeFullPage renders the whole feature pages (a tall window)
// with a done try and the preview open, for looking at them:
//
//	VOXTNEW_SNAPSHOTS=/tmp/shots go test -run TestTranscribeFullPage ./app
func TestTranscribeFullPage(t *testing.T) {
	out := os.Getenv("VOXTNEW_SNAPSHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_SNAPSHOTS to a directory")
	}
	os.MkdirAll(out, 0o755)
	w, _ := snapshotSize()
	for _, feature := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite} {
		for _, dark := range []bool{false, true} {
			a, tt := trTester(t)
			a.navigate("/" + feature)
			tt.SetSize(w, 2600)
			setSnapshotMode(a, tt, dark)
			readyModels(a)
			if feature == hotkey.Transcribe {
				a.updateSettings(func(s *settings.Settings) {
					s.Features.Transcribe.Hotkeys = append(s.Features.Transcribe.Hotkeys, settings.Hotkey{Keys: "Fn+Shift", Trigger: settings.TriggerDouble}, settings.Hotkey{Keys: "K"})
				})
			}
			frames(tt)
			s := trySnapshot(a, session.Done)
			s.Kind = featureKind(feature)
			switch feature {
			case hotkey.Translate:
				s.Raw, s.Result, s.TargetLanguage = "嗯 会议改到周四下午四点", "The meeting moves to Thursday at 4 pm.", "en"
			case hotkey.Rewrite:
				s.Raw, s.Title, s.Result = "write a short note saying I will be late", "Running late", "Sorry, I'm running about ten minutes late. Start without me."
			}
			a.sessionChanged(s)
			frames(tt)
			name := "page-" + feature + "-full-light.png"
			if dark {
				name = "page-" + feature + "-full-dark.png"
			}
			f, err := os.Create(filepath.Join(out, name))
			if err != nil {
				t.Fatal(err)
			}
			png.Encode(f, tt.Image())
			f.Close()
			if feature == hotkey.Translate && !dark {
				// A prompt of one's own that names the language: the warning (#3956).
				a.savePrompt(feature, "Translate Chinese into English.")
				frames(tt)
				f, err := os.Create(filepath.Join(out, "page-translate-own-prompt-light.png"))
				if err != nil {
					t.Fatal(err)
				}
				png.Encode(f, tt.Image())
				f.Close()
			}
		}
	}
}
