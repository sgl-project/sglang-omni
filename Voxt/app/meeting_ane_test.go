package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/ane"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// aneHelper gives a voxtnew-ane beside a's helper.
func aneHelper(t *testing.T, a *app) string {
	t.Helper()
	dir := t.TempDir()
	host := a.host
	a.host = &helperHost{bin: filepath.Join(dir, "voxtnew-helper")}
	defer func() { a.host = host }() // the settings' changes talk to the helper
	bin := filepath.Join(dir, ane.BinName)
	if err := os.WriteFile(bin, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	a.findMeetingANE()
	return bin
}

// With the switch on, meetings use the chosen model once it is installed
// (2B unless Nano is chosen). VOXTNEW_ANE_MODEL overrides it with a folder of
// compiled models. Without voxtnew-ane beside the helper, neither applies.
func TestMeetingANESetup(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	a.models, _ = openTestModels(t)
	a.prefs.Features.Meeting.PowerSaving = true
	host := a.host
	a.host = &helperHost{bin: filepath.Join(t.TempDir(), "voxtnew-helper")}
	a.findMeetingANE()
	a.host = host
	if e := a.meetingANE(); e != nil {
		t.Fatalf("no voxtnew-ane: %+v, want none", e)
	}
	bin := aneHelper(t, a)
	if e := a.meetingANE(); e != nil || a.meetingANEOn() {
		t.Fatalf("not downloaded: %+v, want none", e)
	}
	a.models, _ = openTestModels(t, models.ANECohere2B)
	e := a.meetingANE()
	if e == nil || e.Bin != bin || e.Dir != a.models.Dir(models.ANECohere2B) || e.Idle != aneIdle {
		t.Fatalf("engine %+v, want %s on 2B", e, bin)
	}
	if again := a.meetingANE(); again != e || !a.meetingANEOn() {
		t.Fatal("a second meeting got another engine")
	}
	a.setMeetingANEModel(models.ANECohereNano)
	if aneModelIndex(a.prefs.Features.Meeting) != 0 {
		t.Fatal("the model changed while the switch was on")
	}
	a.prefs.Features.Meeting.PowerSaving = false
	a.setMeetingANEModel(models.ANECohereNano)
	a.prefs.Features.Meeting.PowerSaving = true
	if e := a.meetingANE(); e != nil || aneModelIndex(a.prefs.Features.Meeting) != 1 {
		t.Fatalf("Nano chosen, not downloaded: %+v, want none", e)
	}
	a.setMeetingPowerSaving(false)
	a.setMeetingANEModel("")
	if e := a.meetingANE(); e != nil || a.meetingANEOn() {
		t.Fatalf("switched off: %+v, want none", e)
	}
	t.Setenv(aneModelEnv, "/models/cohere")
	if e := a.meetingANE(); e == nil || e.Dir != "/models/cohere" {
		t.Fatalf("environment: %+v, want /models/cohere", e)
	}
}

// On the Neural Engine, voxtnew-ane recognises both tracks, live and in the
// final pass. No speech model opens, and MTD does not take the system track
// even with speaker labels on. Reprocess with the speech model opens the
// speech model.
func TestMeetingOnTheNeuralEngine(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.General.MainLanguage = "zh-Hans"
	a.prefs.Features.Meeting.Speakers = true
	a.local = &meetingMTDLocal{provider: &meetingDiarizerFake{}}
	if !a.meetingMTDReady() {
		t.Fatal("MTD is not ready without the Neural Engine: the test proves nothing")
	}
	aneHelper(t, a)
	t.Setenv(aneModelEnv, "models")
	e := a.meetingANE()
	l := &meetingGateLocal{}
	a.local = l
	for _, src := range []meeting.Source{meeting.SourceMic, meeting.SourceSystem} {
		ta, err := a.meetingTrackASR(context.Background(), src)
		if err != nil {
			t.Fatal(err)
		}
		if ta.Streamer != e || ta.File != e || !ta.Caps.Stream || ta.Pieces.Max <= 0 || !ta.SentencePieces || !ta.OwnVAD || ta.VADModel != nil {
			t.Errorf("%s: %+v, want the engine live and final, in pieces", src, ta)
		}
		if ta.Lang != "zh-Hans" || ta.StreamReq.Lang != "zh-Hans" || ta.Script != "zh-Hans" {
			t.Errorf("%s: language %q/%q script %q, want zh-Hans", src, ta.Lang, ta.StreamReq.Lang, ta.Script)
		}
	}
	if l.opened != "" {
		t.Errorf("opened %s, want no speech model", l.opened)
	}
	ta, err := a.meetingTrackASR(context.WithValue(context.Background(), speechModelPass{}, true), meeting.SourceSystem)
	if err != nil || ta.Streamer == e || l.opened == "" {
		t.Errorf("with the speech model: %+v, %v, opened %q; want the speech model", ta, err, l.opened)
	}
	a.local = &meetingMTDLocal{provider: &meetingDiarizerFake{}}
	if a.meetingMTDReady() {
		t.Error("MTD ready on the Neural Engine")
	}
	if d, err := a.meetingDiarizer(context.Background()); d != nil || err != nil {
		t.Errorf("diarizer %v, %v; want none", d, err)
	}
}

// TestPowerSavingSwitchWaitsForModel: the switch turns on only once the
// chosen model is installed and loaded (a refused switch shows the setting
// again); a failed load sends meetings to the speech model; a missing or
// deleted model turns the switch off; an installed model not loaded (a
// delete that failed) is loaded again, and again once Nemotron 3 arrives.
func TestPowerSavingSwitchWaitsForModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	a.models, _ = openTestModels(t, models.ANECohere2B)
	aneHelper(t, a)
	a.settingsForm.powerSaving = true // the switch, flipped by the click
	a.setMeetingPowerSaving(true)
	if a.prefs.Features.Meeting.PowerSaving || a.settingsForm.powerSaving {
		t.Fatal("turned on before the model loaded")
	}
	a.warm = aneWarm{ready: true}
	a.aneMu.Lock()
	a.aneWarmed = a.aneEng // loaded, but without Nemotron 3
	a.aneMu.Unlock()
	a.setMeetingPowerSaving(true)
	if a.prefs.Features.Meeting.PowerSaving {
		t.Fatal("turned on before Nemotron 3 loaded")
	}
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero, models.AuxNemotronDiar)
	e := a.aneEngine()
	a.aneMu.Lock()
	a.aneWarmed = e
	a.aneMu.Unlock()
	a.setMeetingPowerSaving(true)
	if !a.prefs.Features.Meeting.PowerSaving || a.meetingANE() == nil || e.Diar == "" {
		t.Fatal("ready model with Nemotron 3: the switch did not turn on")
	}
	a.meetSnap.State = meeting.StatePaused // a meeting keeps its route and its speaker labeller
	a.setMeetingPowerSaving(false)
	if !a.prefs.Features.Meeting.PowerSaving {
		t.Fatal("turned off during a meeting")
	}
	a.meetSnap.State = meeting.StateIdle
	a.aneMu.Lock()
	a.aneFailed = a.aneEng
	a.aneMu.Unlock()
	if a.meetingANE() != nil || a.meetingANEOn() {
		t.Fatal("failed load: meetings still use the Neural Engine")
	}
	a.models, _ = openTestModels(t)
	a.checkPowerSaving()
	if a.prefs.Features.Meeting.PowerSaving {
		t.Fatal("model gone: the switch stayed on")
	}
	a.models, _ = openTestModels(t, models.ANECohere2B)
	a.prefs.Features.Meeting.PowerSaving = true
	a.deleteMeetingANE(models.ANECohere2B)
	if a.prefs.Features.Meeting.PowerSaving {
		t.Fatal("deleted the model in use: the switch stayed on")
	}
	// A delete that failed leaves the model installed; Nemotron 3 is not
	// there yet (its download failed, so the test downloads nothing).
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero)
	a.aneNeedsTried = true // no download in the test
	a.warm = aneWarm{}
	a.meetingANEInstalled()
	if a.warm == (aneWarm{}) {
		t.Fatal("installed, not loaded: no load started")
	}
	a.aneMu.Lock()
	a.aneWarmed = a.aneEng
	a.aneMu.Unlock()
	a.warm = aneWarm{ready: true}
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero, models.AuxNemotronDiar)
	a.meetingANEInstalled()
	if e := a.aneEngine(); e == nil || e.Diar != a.models.Dir(models.AuxNemotronDiar) || a.warm.ready {
		t.Fatalf("Nemotron 3 arrived: engine %+v, warm %+v; want a new engine with it, loading", e, a.warm)
	}
}

// The power-saving row shows both models with Download, progress and
// Cancel, or Delete, and the chosen model's load status, with the switch on
// or off. The switch can turn on only once the chosen model is ready, and
// the model is locked while it is on.
func TestPowerSavingRow(t *testing.T) {
	tr := i18n.NewTranslator("en")
	row := func(change func(*settingsExperimentalStateInput)) powerSavingViewState {
		c := settingsExperimentalStateInput{ANEBin: true, ANEStatus: map[string]models.Status{}}
		change(&c)
		return buildPowerSavingViewState(tr, c)
	}
	if r := row(func(c *settingsExperimentalStateInput) { c.ANEBin = false }); r.Warning == "" || len(r.Models) > 0 {
		t.Errorf("no voxtnew-ane: %+v", r)
	}
	r := row(func(*settingsExperimentalStateInput) {})
	if r.On || r.CanTurnOn || r.ModelLocked || len(r.Models) != 2 || r.Models[0].ID != models.ANECohere2B || r.Choice != 0 || r.Choices[0] != "2B (recommended)" || r.Choices[1] != "Nano" ||
		!r.Models[0].CanDownload || !strings.Contains(r.Models[0].Size, "download") || !strings.HasPrefix(r.Status, "Download the chosen model") ||
		!strings.Contains(r.NeedsNote, "Nemotron 3") {
		t.Errorf("not downloaded: %+v", r)
	}
	r = row(func(c *settingsExperimentalStateInput) {
		c.Features.Meeting.PowerSavingModel = models.ANECohereNano
		c.ANEStatus[models.ANECohereNano] = models.Status{Downloading: true, Done: 1, Total: 4}
		c.ANEStatus[models.ANECohere2B] = models.Status{Err: errors.New("offline")}
	})
	if r.Choice != 1 || !r.Models[1].CanCancel || r.Models[1].Progress != 0.25 || !r.Models[0].CanDownload || r.Models[0].Error == "" {
		t.Errorf("Nano downloading, 2B failed: %+v", r)
	}
	installed := func(w aneWarm) func(*settingsExperimentalStateInput) {
		return func(c *settingsExperimentalStateInput) {
			c.ANEStatus[models.ANECohere2B], c.ANEWarm = models.Status{Installed: true}, w
			c.ANEStatus[models.AuxNemotronDiar], c.ANESpeakers = models.Status{Installed: true}, w.ready
		}
	}
	nemotron := func(st models.Status, speakers bool) func(*settingsExperimentalStateInput) {
		return func(c *settingsExperimentalStateInput) {
			installed(aneWarm{ready: true})(c)
			c.ANEStatus[models.AuxNemotronDiar], c.ANESpeakers = st, speakers
		}
	}
	if r := row(nemotron(models.Status{Downloading: true, Done: 1, Total: 2}, false)); r.CanTurnOn || !strings.Contains(r.Status, "Nemotron 3") || !strings.Contains(r.Status, "50%") {
		t.Errorf("Nemotron 3 downloading: %+v", r)
	}
	if r := row(nemotron(models.Status{Err: errors.New("offline")}, false)); r.CanTurnOn || !strings.Contains(r.Warning, "Nemotron 3") || !r.CanRetryNeeds {
		t.Errorf("Nemotron 3 failed: %+v", r)
	}
	if r := row(nemotron(models.Status{Installed: true}, false)); r.CanTurnOn || !strings.HasPrefix(r.Status, "Preparing") {
		t.Errorf("Nemotron 3 installed, the loaded engine without it: %+v", r)
	}
	if r := row(installed(aneWarm{loading: true})); !strings.HasPrefix(r.Status, "Preparing") || !r.Models[0].CanDelete || r.CanTurnOn {
		t.Errorf("loading: %+v", r)
	}
	if r := row(installed(aneWarm{err: "no ANE"})); !strings.Contains(r.Warning, "no ANE") || r.CanTurnOn {
		t.Errorf("load failed: %+v", r)
	}
	if r := row(installed(aneWarm{ready: true})); !r.CanTurnOn || !strings.HasPrefix(r.Status, "The model is ready") {
		t.Errorf("ready, off: %+v", r)
	}
	on := func(c *settingsExperimentalStateInput) {
		installed(aneWarm{ready: true})(c)
		c.Features.Meeting.PowerSaving = true
	}
	if r := row(on); !r.On || !r.ModelLocked || !strings.HasPrefix(r.LockNote, "Using 2B.") || r.Status != "Meetings are recognised on the Neural Engine." {
		t.Errorf("ready, on: %+v", r)
	}
	if r := row(func(c *settingsExperimentalStateInput) { on(c); c.MeetingActive = true }); !r.Locked || !strings.Contains(r.Status, "current meeting ends") {
		t.Errorf("during a meeting: %+v", r)
	}
}

// Reprocess with the speech model shows beside Reprocess transcript only
// while meetings use the Neural Engine.
func TestMeetingDetailOffersSpeechModel(t *testing.T) {
	tr := i18n.NewTranslator("en")
	in := meetingDetailStateInput{Meeting: store.Meeting{ID: "m", Status: store.MeetingDone, Audio: "m.m4a"}}
	if s := buildMeetingDetailViewState(tr, in); !s.CanReprocess || s.CanReprocessSpeech {
		t.Errorf("on the GPU: %+v", s)
	}
	in.OnNeuralEngine = true
	s := buildMeetingDetailViewState(tr, in)
	if !s.CanReprocessSpeech {
		t.Errorf("on the Neural Engine: %+v", s)
	}
	// The page then says what the dictionary still does.
	tt := ui.NewTester(func(c *ui.Context) { meetingDetailHeader(c, *s, nil, &meetingsLocalUI{}) }, 600, 200)
	frames(tt)
	if _, ok := tt.Find("In power saving, recognition does not get the dictionary's terms. Reprocess with the speech model to use them."); !ok {
		t.Errorf("no dictionary line on the Neural Engine (texts %q)", tt.Texts())
	}
	in.Meeting.Audio = ""
	if s := buildMeetingDetailViewState(tr, in); s.CanReprocessSpeech {
		t.Errorf("no recording: %+v", s)
	}
}

// TestNeuralEngineWarmFollowsTheEngine: when the engine changes while it
// loads (Nemotron 3 arrives, or a meeting makes the new engine first), the
// new one loads and the state never stays "loading"; Nemotron 3 another app
// downloaded is claimed once, not fetched again and again.
func TestNeuralEngineWarmFollowsTheEngine(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	aneHelper(t, a)
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	drain := func() {
		for len(queued) > 0 {
			fn := queued[0]
			queued = queued[1:]
			fn()
		}
	}
	a.modelStatus = map[string]models.Status{models.AuxNemotronDiar: {Err: errors.New("offline")}}
	a.aneNeedsTried = true // nothing to download in this part

	// Nemotron 3 arrives while the engine without it loads.
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero)
	a.warmMeetingANE()
	e1 := a.aneWarming
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero, models.AuxNemotronDiar)
	a.meetingANEInstalled()
	if e2 := a.aneEngine(); e1 == nil || e2 == e1 || e2.Diar == "" || a.aneWarming != e2 {
		t.Fatalf("Nemotron 3 arrived mid-load: warming %p, engine %+v; want the new engine loading", a.aneWarming, e2)
	}
	drain()
	if a.warm.loading || a.aneWarming != nil {
		t.Fatalf("after both loads: warm %+v, warming %p; want done", a.warm, a.aneWarming)
	}

	// A meeting makes the new engine while the old one loads.
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero)
	a.warmMeetingANE()
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero, models.AuxNemotronDiar)
	e3 := a.aneEngine() // the meeting's
	drain()
	if a.warm.loading || a.aneWarming != nil {
		t.Fatalf("engine replaced mid-load: warm %+v, warming %p; want the new one loaded", a.warm, a.aneWarming)
	}
	a.aneMu.Lock()
	loaded := a.aneFailed == e3 || a.aneWarmed == e3
	a.aneMu.Unlock()
	if !loaded {
		t.Fatal("engine replaced mid-load: the new engine never loaded")
	}

	// A download that returns at once (a closed manager, as another app's
	// copy on disk does) posts modelsChanged once, not again and again.
	a.aneNeedsTried = false
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero)
	a.models.Close()
	a.modelStatus = map[string]models.Status{}
	a.downloadMeetingANENeeds()
	posts := 0
	for len(queued) > 0 {
		if posts++; posts > 5 {
			t.Fatal("downloadMeetingANENeeds looped through modelsChanged")
		}
		fn := queued[0]
		queued = queued[1:]
		fn()
	}
	if !a.aneNeedsTried { // the posts are modelsChanged and the warm-up it starts
		t.Fatalf("closed manager: %d posts, tried %v; want tried", posts, a.aneNeedsTried)
	}

	// Another app's Nemotron 3 is on disk: claimed once, no loop.
	a.postQueue = nil
	a.aneNeedsTried = false
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero)
	a.modelStatus = map[string]models.Status{models.AuxNemotronDiar: {OnDisk: true}}
	a.downloadMeetingANENeeds()
	if !a.aneNeedsTried {
		t.Fatal("Nemotron 3 on disk: not claimed")
	}
}

// TestAMeetingHoldsTheNeuralEngine: voxtnew-ane stays up while a meeting on
// it is active, so a pause keeps its speakers.
func TestAMeetingHoldsTheNeuralEngine(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	a.prefs.Features.Meeting.PowerSaving = true
	aneHelper(t, a)
	a.models, _ = openTestModels(t, models.ANECohere2B)
	e := a.meetingANE()
	a.holdMeetingANE(true)
	if e == nil || a.aneHeld != e {
		t.Fatalf("held %p, want the meeting's engine %p", a.aneHeld, e)
	}
	a.holdMeetingANE(false)
	if a.aneHeld != nil {
		t.Fatal("still held after the meeting")
	}
	a.prefs.Features.Meeting.PowerSaving = false
	if a.holdMeetingANE(true); a.aneHeld != nil {
		t.Fatal("held for a meeting on the speech model")
	}
}
