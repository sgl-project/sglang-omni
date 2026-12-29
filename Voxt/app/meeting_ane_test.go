package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	fammodels "github.com/hehehai/actnowkit/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/ane"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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
	if aneModelID(a.prefs.Features.Meeting) != models.ANECohere2B {
		t.Fatal("the model changed while the switch was on")
	}
	a.prefs.Features.Meeting.PowerSaving = false
	a.setMeetingANEModel(models.ANECohereNano)
	a.prefs.Features.Meeting.PowerSaving = true
	if e := a.meetingANE(); e != nil || aneModelID(a.prefs.Features.Meeting) != models.ANECohereNano {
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
// chosen model is installed and loaded; a failed load sends meetings to the speech model; a missing or
// deleted model turns the switch off; an installed model not loaded (a
// delete that failed) is loaded again, and again once Nemotron 3 arrives.
func TestPowerSavingSwitchWaitsForModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	a.models, _ = openTestModels(t, models.ANECohere2B)
	aneHelper(t, a)
	a.setMeetingPowerSaving(true)
	if a.prefs.Features.Meeting.PowerSaving {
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
	a.deleteModel(models.ANECohere2B, fammodels.ThisApp)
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

// The Neural Engine models that are installed are choices of a meeting's
// speech model, and the chosen one says how it is doing.
func TestMeetingSpeechModelsOnTheNeuralEngine(t *testing.T) {
	ready := func() meetingANEInput {
		return meetingANEInput{Bin: true, Speakers: true, Warm: aneWarm{ready: true}, Status: map[string]models.Status{
			models.ANECohere2B: {Installed: true}, models.AuxNemotronDiar: {Installed: true}}}
	}
	build := func(on bool, change func(*meetingANEInput)) settingsMeetingViewState {
		input := ready()
		change(&input)
		return buildSettingsMeetingViewState(i18n.NewTranslator("en"), settingsMeetingStateInput{Meeting: settings.Meeting{PowerSaving: on}, ANE: input})
	}
	off := build(false, func(*meetingANEInput) {})
	if len(off.ASROptions) != 2 || off.ASROptions[1].Code != models.ANECohere2B || off.ASRDisabled || off.ASRSelected != "Automatic" || off.ASRNote != "" {
		t.Errorf("2B installed, not chosen: %+v", off)
	}
	if s := build(true, func(in *meetingANEInput) { in.Bin = false }); len(s.ASROptions) != 1 || !strings.HasPrefix(s.ASRNote, "This build does not support") {
		t.Errorf("no voxtnew-ane: %+v", s)
	}
	for _, test := range []struct {
		name, note string
		on         bool
		change     func(*meetingANEInput)
	}{
		{"in use", "Runs on the Neural Engine", true, func(*meetingANEInput) {}},
		{"chosen, loading", "Preparing", false, func(in *meetingANEInput) { in.Wanted, in.Warm = true, aneWarm{loading: true} }},
		{"load failed", "Could not load the Neural Engine model (no ANE)", true, func(in *meetingANEInput) { in.Warm = aneWarm{err: "no ANE"} }},
		{"Nemotron 3 downloading", "Downloading Nemotron 3, which tells the speakers apart (50%)", true, func(in *meetingANEInput) {
			in.Status[models.AuxNemotronDiar] = models.Status{Downloading: true, Done: 1, Total: 2}
		}},
		{"Nemotron 3 failed", "Could not download Nemotron 3", true, func(in *meetingANEInput) {
			in.Status[models.AuxNemotronDiar] = models.Status{Err: errors.New("offline")}
		}},
		{"engine without Nemotron 3", "Preparing", true, func(in *meetingANEInput) { in.Speakers = false }},
		{"in a meeting", "You can change it once the meeting ends", true, func(in *meetingANEInput) { in.MeetingActive = true }},
	} {
		if s := build(test.on, test.change); s.ASRSelected != s.ASROptions[1].Label || !strings.HasPrefix(s.ASRNote, test.note) {
			t.Errorf("%s: selected %q, note %q", test.name, s.ASRSelected, s.ASRNote)
		}
	}
}

// TestChooseNeuralEngineModel: chosen, a Neural Engine model takes over once
// it is ready; another speech model takes meetings off it; neither happens
// during a meeting.
func TestChooseNeuralEngineModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	t.Setenv(aneModelEnv, "")
	a.models, _ = openTestModels(t, models.ANECohere2B, models.VADSilero, models.AuxNemotronDiar)
	aneHelper(t, a)
	a.aneNeedsTried = true
	on := func() bool { return a.prefs.Features.Meeting.PowerSaving }
	a.setMeetingASR(models.ANECohere2B)
	if on() || !a.aneWanted {
		t.Fatal("used before it is ready")
	}
	a.warm = aneWarm{ready: true}
	e := a.aneEngine()
	a.aneMu.Lock()
	a.aneWarmed = e
	a.aneMu.Unlock()
	a.meetingANEWanted()
	if !on() || a.aneWanted {
		t.Fatal("ready, and not used")
	}
	a.meetSnap.State = meeting.StateRecording
	a.setMeetingASR(models.ASRFast)
	if !on() || a.prefs.Features.Meeting.ASR == models.ASRFast {
		t.Fatal("changed during a meeting")
	}
	a.meetSnap.State = meeting.StateIdle
	a.setMeetingASR(models.ASRFast)
	if on() || a.prefs.Features.Meeting.ASR != models.ASRFast {
		t.Fatalf("another model: %+v", a.prefs.Features.Meeting)
	}
	a.meetSnap.State = meeting.StateRecording
	a.setMeetingASR(models.ANECohere2B)
	if on() || a.aneWanted {
		t.Error("chosen during a meeting")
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
	if s := buildMeetingDetailViewState(tr, in); !s.CanReprocessSpeech {
		t.Errorf("on the Neural Engine: %+v", s)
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
