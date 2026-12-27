package main

import (
	"context"
	"errors"
	"github.com/hehehai/actnowkit/conformance"
	fammodels "github.com/hehehai/actnowkit/models"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models/modelstest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/resident"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// fakeOmni makes this test binary the app's Omni runtime (omnitest) and
// returns the fake's log.
func fakeOmni(t *testing.T, o omnitest.Opts) string {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	o.Log = filepath.Join(t.TempDir(), "omni.jsonl")
	old := omniLocate
	omniLocate = func() (string, error) { return self, nil }
	t.Cleanup(func() { omniLocate = old })
	k, v, _ := strings.Cut(omnitest.Env(o)[0], "=")
	t.Setenv(k, v)
	return o.Log
}

// TestSessionOmni: a Transcribe session through the app's own local
// models (the Library and localOpeners) over the fake Omni server: the
// live preview while recording, then the Final; Silero (installed with
// the speech model) gates the stream; deleting the model unloads it;
// quitting stops the servers.
func TestSessionOmni(t *testing.T) {
	log := fakeOmni(t, omnitest.Opts{Text: "来自 Omni 的文本"})
	events := omniEvents(t)
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		s.Features.Transcribe.Enhance = false
		s.General.MainLanguage = "zh"
	}, realLocal{installed: []string{models.ASRFast, models.VADSilero}})
	// The live text comes while recording: stop once the first partial
	// showed and the recording is longer than the shortest one kept. The
	// fake helper sends a level before each 100 ms frame, so five levels
	// are at least 400 ms recorded, whether or not the preview goes on
	// (it may stop on a busy Mac: no later partial comes, and the shown
	// one may go).
	partial := false
	a.pump("a live partial", func() bool {
		partial = partial || a.sess.State == session.Recording && strings.HasPrefix(a.sess.Partial, "partial ")
		return partial && a.sess.State == session.Recording && len(a.sess.Levels) >= 5
	})
	a.stopSession()
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	end := a.sess
	if end.State != session.Done || end.Raw != "来自 Omni 的文本" || end.ASR.ID != models.ASRFast {
		t.Fatalf("end %s %+v %q", end.State, end.Problem, end.Raw)
	}
	rs := omnitest.Records(log)
	finals := omnitest.Of(rs, "final")
	if len(omnitest.Of(rs, "launch")) != 2 || len(finals) != 1 || finals[0].Fields["language"] != "zh" || len(omnitest.Of(rs, "vad-stream")) != 1 {
		t.Errorf("omni records %+v", rs)
	}

	// Deleting the model stops its server first.
	if _, err := a.localLib.Delete(context.Background(), models.ASRFast, fammodels.ThisApp); err != nil {
		t.Fatal(err)
	}
	waitUnloaded(t, events, models.ASRFast)
	if n := len(omnitest.Of(omnitest.Records(log), "shutdown")); n != 1 {
		t.Errorf("%d servers shut down after the delete", n)
	}
	a.quit()
	if n := len(omnitest.Of(omnitest.Records(log), "shutdown")); n != 2 {
		t.Errorf("%d servers shut down", n)
	}
	if _, err := a.openOmniASR(context.Background(), models.ASRFast, t.TempDir()); !errors.Is(err, local.ErrNoRuntime) {
		t.Errorf("an open after quit: %v", err)
	}
}

// omniEvents reports the model events (Config.OnModel) of the omni
// runtimes made from now on.
func omniEvents(t *testing.T) chan resident.Event {
	ch := make(chan resident.Event, 256)
	newRT := omniNewRuntime
	omniNewRuntime = func(c omni.Config) *omni.Runtime {
		c.OnModel = reportTo(ch, c.OnModel)
		return newRT(c)
	}
	t.Cleanup(func() { omniNewRuntime = newRT })
	return ch
}

// reportTo is a runtime's Config.OnModel that hands each event to on
// (the app's: the runtime file), then sends it on ch.
func reportTo(ch chan<- resident.Event, on func(resident.Event)) func(resident.Event) {
	return func(ev resident.Event) {
		if on != nil {
			on(ev)
		}
		ch <- ev
	}
}

// waitUnloaded waits until the processes of ids exited.
func waitUnloaded(t *testing.T, events <-chan resident.Event, ids ...string) {
	t.Helper()
	timeout := time.After(10 * time.Second)
	for len(ids) > 0 {
		select {
		case ev := <-events:
			if ev.Kind == resident.Unloaded {
				ids = slices.DeleteFunc(ids, func(id string) bool { return id == ev.ID })
			}
		case <-timeout:
			t.Fatalf("%v did not stop", ids)
		}
	}
}

// TestOmniOpener: the opener is cheap after the first call, carries
// Silero only when it is installed, and says "no runtime" without one.
func TestOmniOpener(t *testing.T) {
	fakeOmni(t, omnitest.Opts{})
	a := newSessionApp(t, "", func(*settings.Settings) {}, realLocal{installed: []string{models.ASRFast}})
	dir := a.models.Dir(models.ASRFast)
	p1, err := a.openOmniASR(context.Background(), models.ASRFast, dir)
	if err != nil {
		t.Fatal(err)
	}
	p2, _ := a.openOmniASR(context.Background(), models.ASRFast, dir)
	if p1 != p2 {
		t.Error("a second open made another provider")
	}
	if va, ok := p1.(local.VoiceActivity); !ok || va.VAD() != nil {
		t.Error("a VAD that is not installed")
	}
	if _, err := a.openOmniASR(context.Background(), "llm.fast", dir); err == nil {
		t.Error("a language model opened as speech")
	}

	old := omniLocate
	omniLocate = func() (string, error) { return "", errors.New("no runtime here") }
	defer func() { omniLocate = old }()
	b := &app{}
	if _, err := b.openOmniASR(context.Background(), models.ASRFast, dir); !errors.Is(err, local.ErrNoRuntime) {
		t.Errorf("without a runtime: %v", err)
	}
}

// TestOmniDraft: an installed draft goes with its speech model (the
// provider changes with it), and deleting the draft unloads the model.
func TestOmniDraft(t *testing.T) {
	fakeOmni(t, omnitest.Opts{})
	a := newSessionApp(t, "", func(*settings.Settings) {}, realLocal{installed: []string{models.ASRFast, models.ASRFastDraft}})
	draft := a.models.Dir(models.ASRFastDraft)
	if draft == "" || a.omniDraft(models.ASRFast) != draft {
		t.Fatalf("draft %q, omniDraft %q", draft, a.omniDraft(models.ASRFast))
	}
	if a.omniDraft(models.ASRAccurate) != "" || a.omniDraft(models.ASRFastDraft) != "" || a.omniDraft(models.VADSilero) != "" {
		t.Error("a draft for a model without one installed")
	}
	dir := a.models.Dir(models.ASRFast)
	p1, err := a.openOmniASR(context.Background(), models.ASRFast, dir)
	if err != nil {
		t.Fatal(err)
	}
	if p2, _ := a.openOmniASR(context.Background(), models.ASRFast, dir); p2 != p1 {
		t.Error("a second open made another provider")
	}
	// Faster transcription off (#3873): the draft stays installed, unused,
	// and the provider changes; on again, the draft is back.
	faster := func(on bool) {
		if err := a.settings.Update(context.Background(), func(s *settings.Settings) {
			s.Models.Faster = map[string]bool{models.ASRFast: on}
		}); err != nil {
			t.Fatal(err)
		}
	}
	faster(false)
	if a.omniDraft(models.ASRFast) != "" || !a.models.Installed(models.ASRFastDraft) {
		t.Fatalf("switched off: omniDraft %q", a.omniDraft(models.ASRFast))
	}
	if p3, _ := a.openOmniASR(context.Background(), models.ASRFast, dir); p3 == p1 {
		t.Error("switched off, the provider with the draft")
	}
	faster(true)
	if a.omniDraft(models.ASRFast) != draft {
		t.Errorf("switched on again: omniDraft %q", a.omniDraft(models.ASRFast))
	}
	a.unloadOmni(models.ASRFastDraft)
	if len(a.omniASR) != 0 {
		t.Errorf("%d providers after the draft's unload", len(a.omniASR))
	}
}

func TestOmniSharedDraftOldProviderDoesNotUseDeletedDraft(t *testing.T) {
	log := fakeOmni(t, omnitest.Opts{})
	a := newSessionApp(t, "", func(*settings.Settings) {}, realLocal{installed: []string{models.ASRAccurate, models.ASRAccurateDraft, models.VADSilero}})
	dir := a.models.Dir(models.ASRAccurate)
	provider, err := a.openOmniASR(context.Background(), models.ASRAccurate, dir)
	if err != nil {
		t.Fatal(err)
	}
	draft := a.models.Dir(models.ASRAccurateDraft)
	// Opening the provider warms it with the still-installed draft. Only its relaunch must omit it.
	launches := func() []omnitest.Record {
		return slices.DeleteFunc(omnitest.Of(omnitest.Records(log), "launch"), func(r omnitest.Record) bool {
			return !slices.Contains(r.Args, dir)
		})
	}
	a.pump("the speech server warm-up", func() bool { return len(launches()) == 1 })
	if !slices.Contains(launches()[0].Args, draft) {
		t.Fatal("the initial launch did not use the installed draft")
	}
	if _, err := a.localLib.Delete(context.Background(), models.ASRAccurateDraft, fammodels.ThisApp); err != nil {
		t.Fatal(err)
	}
	transcriber, ok := provider.(asr.FileTranscriber)
	if !ok {
		t.Fatal("provider does not transcribe files")
	}
	// A tone: with Silero installed, audio without speech is not recognised.
	result, err := transcriber.Transcribe(context.Background(), asr.FileRequest{Audio: tone(0.5), Format: "pcm", SampleRate: asr.SampleRate})
	if err != nil {
		t.Fatal(err)
	}
	if result.Text == "" {
		t.Fatal("no transcript after the draft was deleted")
	}
	if got := launches(); len(got) != 2 || slices.Contains(got[1].Args, "--draft-model-path") {
		t.Errorf("expected one relaunch without the deleted draft, got %v", got)
	}
}

// TestOmniSharedDraftUnload: the 1.7B draft serves both 1.7B quants
// once downloaded, unless models.faster turns it off; deleting the draft unloads both speech models,
// which then start and run without it.
func TestOmniSharedDraftUnload(t *testing.T) {
	log := fakeOmni(t, omnitest.Opts{})
	events := omniEvents(t)
	a := newSessionApp(t, "", func(*settings.Settings) {}, realLocal{installed: []string{models.ASRAccurate, models.ASRQwen6bit, models.ASRAccurateDraft, models.VADSilero}})
	draft := a.models.Dir(models.ASRAccurateDraft)
	if draft == "" {
		t.Fatal("no shared draft")
	}
	if a.omniDraft(models.ASRAccurate) != draft {
		t.Errorf("the 8bit keeps the old default: omniDraft %q", a.omniDraft(models.ASRAccurate))
	}
	if a.omniDraft(models.ASRQwen6bit) != draft {
		t.Errorf("the downloaded draft is not used for the 6bit: omniDraft %q", a.omniDraft(models.ASRQwen6bit))
	}
	if err := a.settings.Update(context.Background(), func(s *settings.Settings) {
		s.Models.Faster = map[string]bool{models.ASRQwen6bit: false}
	}); err != nil {
		t.Fatal(err)
	}
	if a.omniDraft(models.ASRQwen6bit) != "" {
		t.Fatalf("switched off in the settings file: omniDraft %q", a.omniDraft(models.ASRQwen6bit))
	}
	if err := a.settings.Update(context.Background(), func(s *settings.Settings) { s.Models.Faster = nil }); err != nil {
		t.Fatal(err)
	}
	launches := func() []omnitest.Record { return omnitest.Of(omnitest.Records(log), "launch") }
	// One speech server at a time (the runtime retires a sibling's): open
	// one, wait for its launch, then the other.
	for i, id := range []string{models.ASRAccurate, models.ASRQwen6bit} {
		if _, err := a.openOmniASR(context.Background(), id, a.models.Dir(id)); err != nil {
			t.Fatal(err)
		}
		a.pump("the server", func() bool { return len(launches()) == i+2 }) // the VAD's is the first
	}
	for _, l := range launches()[1:] {
		if !slices.Contains(l.Args, "--draft-model-path") {
			t.Fatalf("the shared draft not in the launch: %v", l.Args)
		}
	}
	if _, err := a.localLib.Delete(context.Background(), models.ASRAccurateDraft, fammodels.ThisApp); err != nil {
		t.Fatal(err)
	}
	waitUnloaded(t, events, models.ASRQwen6bit) // the server current at the delete
	// Both servers' processes exited (the 8bit's when the 6bit's launch
	// retired it).
	a.pump("both servers stopped", func() bool { return len(omnitest.Of(omnitest.Records(log), "shutdown")) == 2 })
	if len(a.omniASR) != 0 {
		t.Fatalf("%d providers after the draft's delete", len(a.omniASR))
	}
	// Without the draft both models start and run as before: no draft in
	// the launch.
	before := len(launches())
	for i, id := range []string{models.ASRAccurate, models.ASRQwen6bit} {
		if _, err := a.openOmniASR(context.Background(), id, a.models.Dir(id)); err != nil {
			t.Fatalf("reopen %s: %v", id, err)
		}
		a.pump("the server again", func() bool { return len(launches()) == before+i+1 })
	}
	for _, l := range launches()[before:] {
		if slices.Contains(l.Args, "--draft-model-path") {
			t.Errorf("a relaunch with the deleted draft: %v", l.Args)
		}
	}
	for _, id := range []string{models.ASRAccurate, models.ASRQwen6bit} {
		if a.omniDraft(id) != "" {
			t.Errorf("%s: a draft without its files", id)
		}
	}
}

// eventually waits for cond, at most 10 s.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(20 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timed out: %s", what)
}

// TestOmniSpecsAreTheCatalogue: every omni model of the catalogue (but the
// tokenizers, files of another) has a spec of the same repo and commit, and
// every spec a catalogue entry.
func TestOmniSpecsAreTheCatalogue(t *testing.T) {
	n := 0
	for _, m := range models.Catalog() {
		if m.Runtime != models.Omni || m.Kind == models.Aux || m.Kind == models.Draft { // a draft rides on its model's server
			continue
		}
		n++
		s, ok := omni.Lookup(m.ID)
		if !ok || s.Repo != m.Repo || s.Revision != m.Revision || (s.ASR != nil) != (m.Kind == models.ASR) {
			t.Errorf("%s: spec %+v, catalogue %s@%s", m.ID, s, m.Repo, m.Revision)
		}
	}
	if len(omni.Models()) != n {
		t.Errorf("%d specs, %d omni models in the catalogue", len(omni.Models()), n)
	}
}

// TestOmniFolderLinksTheTokenizer: a Whisper model's server gets a folder
// with its own files and its tokenizer's; a model without one, its own.
func TestOmniFolderLinksTheTokenizer(t *testing.T) {
	m, hub := openTestModels(t, models.ASRWhisperSmall, models.AuxWhisperSmall, models.ASRFast)
	a := &app{models: m}
	a.omniCache = t.TempDir()
	own := m.Dir(models.ASRFast)
	if got, err := a.omniFolder(models.ASRFast, own); err != nil || got != own {
		t.Errorf("qwen: %q, %v", got, err)
	}
	dir, err := a.omniFolder(models.ASRWhisperSmall, m.Dir(models.ASRWhisperSmall))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"config.json", "weights.npz", "vocab.json", "tokenizer_config.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
	if !strings.HasPrefix(dir, a.omniCache) || strings.HasPrefix(dir, hub) {
		t.Errorf("folder %s", dir)
	}
	// Opened again, the links stay as they are: a server may be loading.
	before, _ := os.Lstat(filepath.Join(dir, "vocab.json"))
	if again, err := a.omniFolder(models.ASRWhisperSmall, m.Dir(models.ASRWhisperSmall)); err != nil || again != dir {
		t.Fatalf("again: %q, %v", again, err)
	}
	if after, err := os.Lstat(filepath.Join(dir, "vocab.json")); err != nil || !os.SameFile(before, after) {
		t.Errorf("the links were made again: %v", err)
	}
	b, _ := openTestModels(t, models.ASRWhisperSmall)
	if _, err := (&app{models: b}).omniFolder(models.ASRWhisperSmall, b.Dir(models.ASRWhisperSmall)); !errors.Is(err, local.ErrNotInstalled) {
		t.Errorf("without the tokenizer: %v", err)
	}
}

// openTestModels is a Manager over a temporary model library with the
// models ids installed (sparse files), and its $HUB.
func openTestModels(t *testing.T, ids ...string) (*models.Manager, string) {
	t.Helper()
	fx := conformance.New(t)
	if err := modelstest.Seed(fx.Hub, ids...); err != nil {
		t.Fatal(err)
	}
	m := models.Open(models.Options{Store: fx.Peer("dev.hehehai.voxtnew")})
	t.Cleanup(m.Close)
	return m, fx.Hub
}

// TestWarmSpeech: Transcribe's speech model starts loading once the app
// is ready, and the model chosen instead as soon as it is chosen, both
// before any session; a helper that starts again loads nothing.
func TestWarmSpeech(t *testing.T) {
	log := fakeOmni(t, omnitest.Opts{})
	a := newSessionApp(t, "", func(s *settings.Settings) { s.Features.Transcribe.ASR = models.ASRFast },
		realLocal{installed: []string{models.ASRFast, models.ASRAccurate}})
	launched := func(id string) int {
		n, dir := 0, a.models.Dir(id)
		for _, r := range omnitest.Of(omnitest.Records(log), "launch") {
			if slices.Contains(r.Args, dir) {
				n++
			}
		}
		return n
	}
	a.pump("the helper", a.helperReady)
	eventually(t, "the model loading at the start", func() bool { return launched(models.ASRFast) == 1 })
	if launched(models.ASRAccurate) != 0 {
		t.Error("the other model loaded too")
	}
	a.updateSettings(func(s *settings.Settings) { setFeatureModel(s, local.ASR, "transcribe", models.ASRAccurate) })
	a.pump("the chosen model loading", func() bool { return launched(models.ASRAccurate) == 1 })

	a.restartHelper()
	a.pump("the helper stopping", func() bool { return !a.helperReady() })
	a.pump("the helper again", a.helperReady)
	if launched(models.ASRFast) != 1 || launched(models.ASRAccurate) != 1 {
		t.Errorf("after the helper started again: %d and %d launches", launched(models.ASRFast), launched(models.ASRAccurate))
	}
}

// TestOmniWarmOnInstall: where omni.WarmOnInstall (CUDA), the
// Transcribe speech model starts loading once its download ends, not at its
// first session; elsewhere a download loads nothing.
func TestOmniWarmOnInstall(t *testing.T) {
	t.Cleanup(func() { omniWarmOnInstall = false })
	fakeOmni(t, omnitest.Opts{})
	events := omniEvents(t)
	a := newSessionApp(t, "", func(*settings.Settings) {}, realLocal{installed: []string{models.ASRFast}})
	waitLoaded := func(what string) {
		t.Helper()
		timeout := time.After(10 * time.Second)
		for {
			select {
			case ev := <-events:
				if ev.Kind == resident.Loaded && ev.ID == models.ASRFast {
					return
				}
			case <-timeout:
				t.Fatalf("%s: the speech model did not load", what)
			}
		}
	}
	waitLoaded("the app's start") // helperlink.go warms it
	a.unloadOmni(models.ASRFast)
	waitUnloaded(t, events, models.ASRFast)
	if a.meetMgr == nil {
		t.Fatal("no meeting manager")
	}
	omniWarmOnInstall = true
	a.meetSnap.State = meeting.StateRecording  // its model is not retired
	a.modelStatus = map[string]models.Status{} // before: nothing installed
	a.modelsChanged()
	select {
	case ev := <-events:
		t.Fatalf("during a meeting: %+v", ev)
	case <-time.After(300 * time.Millisecond):
	}
	a.meetSnap.State = meeting.StateIdle
	omniWarmOnInstall = false // macOS: the first use loads it
	a.modelStatus = map[string]models.Status{}
	a.modelsChanged()
	select {
	case ev := <-events:
		t.Fatalf("without WarmOnInstall: %+v", ev)
	case <-time.After(300 * time.Millisecond):
	}
	omniWarmOnInstall = true
	a.modelStatus = map[string]models.Status{}
	a.modelsChanged()
	waitLoaded("the download's end")
}

// TestOmniMeetingHoldNoWait: a meeting does not wait for its models to
// load (a cold load is minutes on Windows), nor does its end.
func TestOmniMeetingHoldNoWait(t *testing.T) {
	fakeOmni(t, omnitest.Opts{Mode: omnitest.ModeHang})
	a := newSessionApp(t, "", func(s *settings.Settings) { s.Features.Meeting.ASR = models.ASRFast }, realLocal{installed: []string{models.ASRFast}})
	done := make(chan struct{})
	go func() {
		release := a.omniMeetingHold()
		release()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the meeting waited for its model to load")
	}
}

// TestExportedModels: on Windows the setup guide's pack is the exported
// speech model, whose programs include the draft, and a choice of the MLX
// weights that it replaces is a choice of it.
func TestExportedModels(t *testing.T) {
	models.UseSystem("windows")
	t.Cleanup(func() { models.UseSystem("darwin") })
	a, _ := obTester(t)
	if got, want := a.obPack(), []string{models.ASRAccurate, models.VADSilero}; !slices.Equal(got, want) {
		t.Errorf("pack %v, want %v", got, want)
	}
	for repo, want := range map[string]string{
		"mlx-community/Qwen3-ASR-1.7B-8bit":     models.ASRAccurate,
		"mlx-community/Qwen3-ASR-0.6B-4bit":     models.ASRFast,
		"OpenMOSS-Team/MOSS-Transcribe-Diarize": models.ASRMoss,
	} {
		if got := legacyLocalSpeech("mlx:" + repo); got != want {
			t.Errorf("%s: %q, want %q", repo, got, want)
		}
	}
}

// TestSpeechBackend: on Windows the page offers the ExecuTorch models, or the
// MLX ones once that backend is chosen, and lists what is downloaded either
// way; a Mac has no choice of it. Speaker labels take MOSS of either backend.
func TestSpeechBackend(t *testing.T) {
	translator := i18n.NewTranslator("en")
	listed := func(input modelsViewStateInput) (ids []string) {
		for _, card := range buildModelsViewState(translator, input).ASR {
			for _, row := range card.Rows {
				ids = append(ids, row.ID)
			}
		}
		return ids
	}
	input := modelsViewStateInput{Catalog: models.Catalog(), Settings: settings.Defaults()}
	if buildModelsViewState(translator, input).Backend != nil {
		t.Error("a Mac is offered a backend")
	}

	models.UseSystem("windows")
	t.Cleanup(func() { models.UseSystem("darwin") })
	fast, _ := models.Lookup(models.ASRFast + ".mlx")
	input.Catalog = models.Catalog()
	input.Status = map[string]models.Status{fast.ID: {Installed: true, OnDisk: true}}
	ids := listed(input)
	if !slices.Contains(ids, models.ASRAccurate) || !slices.Contains(ids, fast.ID) || slices.Contains(ids, models.ASRAccurate+".mlx") || slices.Contains(ids, models.ASRQwen6bit) {
		t.Errorf("with ExecuTorch: %v", ids)
	}
	if state := buildModelsViewState(translator, input).Backend; state == nil || state.Value != "" || state.Selection != "ExecuTorch (default)" {
		t.Errorf("%+v", state)
	}
	input.Settings.Models.Backend = "mlx"
	input.Status[fast.ID] = models.Status{Libraries: 600_000_000}
	ids = listed(input)
	if slices.Contains(ids, models.ASRAccurate) || !slices.Contains(ids, models.ASRAccurate+".mlx") || !slices.Contains(ids, models.ASRQwen6bit) {
		t.Errorf("with MLX: %v", ids)
	}
	if state := buildModelsViewState(translator, input).Backend; state == nil || state.Value != "mlx" || state.Selection != "MLX" {
		t.Errorf("%+v", state)
	}
	if got, want := modelSizeTextFor(translator, fast, input.Status[fast.ID]), uitext.HumanBytes(fast.Size()+600_000_000)+" download"; got != want {
		t.Errorf("size %q, want %q with the libraries", got, want)
	}

	meeting := settings.Meeting{Speakers: true}
	moss := models.ASRMoss + ".mlx"
	if id := meetingSpeakerModelID(meeting, map[string]models.Status{moss: {Installed: true}}); id != moss {
		t.Errorf("speaker labels from %s, want %s", id, moss)
	}
	if id := meetingSpeakerModelID(meeting, nil); id != models.ASRMoss {
		t.Errorf("speaker labels from %s", id)
	}
}
