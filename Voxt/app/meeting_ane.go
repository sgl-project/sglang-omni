package main

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/ane"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Power-saving meeting mode (a Neural Engine model chosen in Settings → Meetings → Speech model): voxtnew-ane recognises
// meetings on the Neural Engine with Cohere Transcribe 2 (Nano or 2B,
// catalogue speech models with runtime coreml), live and in the final pass,
// and Nemotron 3 tells the speakers apart. No speech model loads on the GPU.
// VOXTNEW_ANE_MODEL names a folder of compiled models; setting it turns the
// mode on without the switch or a download.
const aneModelEnv = "VOXTNEW_ANE_MODEL"

// aneIdle is how long voxtnew-ane stays up after its last stream: a later
// start reads Core ML's cache in about a second.
const aneIdle = 2 * time.Minute

// meetingANEState holds the engine meetings use. Meeting goroutines read it
// (meetingTrackASR) while settings change it, so aneMu guards it. warm is
// used on the main thread only.
type meetingANEState struct {
	aneMu  sync.Mutex
	aneEng *ane.Engine
	// aneFailed is the engine whose warm-up failed; meetings use the speech
	// model instead of it. aneWarmed is the engine whose warm-up succeeded.
	aneFailed, aneWarmed *ane.Engine
	// aneWarming is the engine warming up, aneNeedsTried that Nemotron 3 was
	// fetched for an installed model this launch (main thread only).
	aneWarming    *ane.Engine
	aneNeedsTried bool
	// aneWanted: a Neural Engine model was chosen, and the mode turns on once it is ready.
	aneWanted bool
	// aneHeld is the engine kept up for the active meeting (main thread only).
	aneHeld *ane.Engine
	// aneBin is voxtnew-ane beside the helper, "" when the build has none
	// (openMeetings looks once).
	aneBin string
	warm   aneWarm
}

// aneWarm is the chosen model's first load onto the Neural Engine, which
// Core ML specialises for this Mac.
type aneWarm struct {
	loading, ready bool
	err            string
}

// speechModelPass marks a final pass that uses the speech model even when
// meetings use the Neural Engine (Reprocess with the speech model).
type speechModelPass struct{}

// aneModels are the catalogue's Neural Engine models, the recommended first.
func aneModels() []models.Model {
	var out []models.Model
	for m := range models.All() {
		if m.NeuralEngine() {
			out = append(out, m)
		}
	}
	slices.SortStableFunc(out, func(x, y models.Model) int {
		switch {
		case x.Default == y.Default:
			return 0
		case x.Default:
			return -1
		}
		return 1
	})
	return out
}

// aneModelID is the Neural Engine model meetings use: the setting's, else
// the recommended one.
func aneModelID(m settings.Meeting) string {
	all := aneModels()
	for _, x := range all {
		if x.ID == m.PowerSavingModel {
			return x.ID
		}
	}
	return all[0].ID
}

// aneDir is the model folder: VOXTNEW_ANE_MODEL if set, else the chosen
// model's folder once it is installed, whether or not the switch is on.
func (a *app) aneDir() string {
	if dir := os.Getenv(aneModelEnv); dir != "" {
		return dir
	}
	m := a.prefs.Features.Meeting
	if a.models == nil || !a.models.Installed(aneModelID(m)) {
		return ""
	}
	return a.models.Dir(aneModelID(m))
}

// meetingANEDir is aneDir while meetings use the Neural Engine: the switch
// is on, or VOXTNEW_ANE_MODEL is set. "" means they use the speech model.
func (a *app) meetingANEDir() string {
	if os.Getenv(aneModelEnv) == "" && !a.prefs.Features.Meeting.PowerSaving {
		return ""
	}
	return a.aneDir()
}

// meetingANE returns the engine meetings use, or nil when they use the
// speech model: the switch is off, or the model failed to load.
func (a *app) meetingANE() *ane.Engine {
	if a.meetingANEDir() == "" {
		return nil
	}
	e := a.aneEngine()
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	if e == nil || e == a.aneFailed {
		return nil
	}
	return e
}

// aneEngine returns the engine for aneDir, nil when no model is installed.
// A model change drops the old engine; it stops after its last stream ends
// (aneIdle).
func (a *app) aneEngine() *ane.Engine {
	dir := a.aneDir()
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	if dir == "" || a.aneBin == "" {
		a.aneEng = nil
		return nil
	}
	vadDir := ""
	if a.models != nil {
		vadDir = a.models.Dir(models.VADSilero)
	}
	// With Nemotron 3 (downloaded with the model) and Silero, a meeting is
	// one stereo stream with speaker labels in every mode (TrackASR.Stereo).
	diarDir := ""
	if vadDir != "" && a.models != nil {
		diarDir = a.models.Dir(models.AuxNemotronDiar)
	}
	if e := a.aneEng; e != nil && e.Dir == dir && e.VAD == vadDir && e.Diar == diarDir {
		return e
	}
	a.aneEng = &ane.Engine{Bin: a.aneBin, Dir: dir, VAD: vadDir, Diar: diarDir, Idle: aneIdle, Log: func(s string) {
		a.meetingLog(core.SeverityInfo, "neural engine: "+s)
	}}
	return a.aneEng
}

// meetingANEOn: meetings use the Neural Engine (memory only, for the views):
// as meetingANE, without making an engine.
func (a *app) meetingANEOn() bool {
	if a.meetingANEDir() == "" || !a.aneBinFound() {
		return false
	}
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	return a.aneEng == nil || a.aneEng != a.aneFailed
}

// aneBinFound: this build has voxtnew-ane (findMeetingANE).
func (a *app) aneBinFound() bool {
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	return a.aneBin != ""
}

// findMeetingANE looks once for voxtnew-ane beside the helper.
func (a *app) findMeetingANE() {
	if a.host == nil || a.host.bin == "" {
		return
	}
	bin := filepath.Join(filepath.Dir(a.host.bin), ane.BinName)
	if _, err := os.Stat(bin); err != nil {
		if runtime.GOOS == "darwin" {
			a.meetingLog(core.SeverityWarning, "neural engine: "+err.Error())
		}
		return
	}
	a.aneMu.Lock()
	a.aneBin = bin
	a.aneMu.Unlock()
}

// warmMeetingANE loads the chosen installed model in the background, with
// the switch on or off. Core ML specialises it for this Mac the first time
// (about a minute); later loads take about a second. The switch can be
// turned on only after this succeeds.
func (a *app) warmMeetingANE() {
	e := a.aneEngine()
	if e == nil {
		a.warm, a.aneWarming = aneWarm{}, nil
		return
	}
	if a.warm.loading && a.aneWarming == e {
		return
	}
	a.warm, a.aneWarming = aneWarm{loading: true}, e
	a.async(func() {
		start := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
		defer cancel()
		err := e.Start(ctx)
		a.post(func() {
			if a.aneWarming != e {
				return // a newer engine's warm-up reports the state
			}
			a.aneWarming = nil
			a.aneMu.Lock()
			current := a.aneEng == e
			if current {
				a.aneFailed, a.aneWarmed = nil, e
				if err != nil {
					a.aneFailed, a.aneWarmed = e, nil
				}
			}
			a.aneMu.Unlock()
			if !current {
				// Replaced while it loaded (Nemotron 3 arrived, or a meeting
				// made the new engine first): load the one meetings use now.
				a.warmMeetingANE()
				return
			}
			a.warm = aneWarm{ready: err == nil}
			if err != nil {
				a.warm.err = err.Error()
				a.meetingLog(core.SeverityWarning, "neural engine: "+err.Error())
				return
			}
			a.meetingLog(core.SeverityInfo, "neural engine: models loaded from "+e.Dir+" in "+time.Since(start).Round(time.Millisecond).String())
			a.meetingANEWanted()
		})
	})
}

// setMeetingPowerSaving turns Power-saving meeting mode on or off, never during
// a meeting, and on only once the chosen model is ready (aneReady).
func (a *app) setMeetingPowerSaving(on bool) {
	// A meeting keeps its route, so its speakers keep one labeller.
	if a.meetSnap.State.Active() || on && !a.aneReady() {
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.PowerSaving = on })
}

// aneReady: the chosen model is installed and its warm-up succeeded, with
// Nemotron 3 loaded.
func (a *app) aneReady() bool {
	return a.aneBinFound() && a.aneDir() != "" && a.warm.ready && a.aneSpeakersLoaded()
}

// aneSpeakersLoaded: the warmed-up engine has Nemotron 3.
func (a *app) aneSpeakersLoaded() bool {
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	return a.aneWarmed != nil && a.aneWarmed == a.aneEng && a.aneWarmed.Diar != ""
}

// checkPowerSaving turns the switch off when the chosen model is not
// installed.
func (a *app) checkPowerSaving() {
	if a.models != nil && a.prefs.Features.Meeting.PowerSaving && a.aneDir() == "" {
		a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.PowerSaving = false })
	}
}

// useMeetingANE makes id, an installed Neural Engine model, the meetings'
// speech model, now or as soon as it is ready.
func (a *app) useMeetingANE(id string) {
	if a.meetSnap.State.Active() {
		return
	}
	if aneModelID(a.prefs.Features.Meeting) != id {
		a.setMeetingPowerSaving(false)
		a.setMeetingANEModel(id)
	} else if !a.aneReady() { // Nemotron 3's download, or the load, may have failed before
		a.aneNeedsTried = false
		a.downloadMeetingANENeeds()
		a.warmMeetingANE()
	}
	a.aneWanted = true
	a.meetingANEWanted()
}

// meetingANEWanted turns the mode on once the model chosen for it is ready.
func (a *app) meetingANEWanted() {
	if a.aneWanted && a.aneReady() && !a.meetSnap.State.Active() {
		a.aneWanted = false
		a.setMeetingPowerSaving(true)
	}
}

// meetingANEInput is how the Neural Engine models are doing, for Settings.
func (a *app) meetingANEInput() meetingANEInput {
	return meetingANEInput{Bin: a.aneBinFound(), Speakers: a.aneSpeakersLoaded(), Wanted: a.aneWanted,
		MeetingActive: a.meetSnap.State.Active(), Status: a.modelStatus, Warm: a.warm}
}

// setMeetingANEModel chooses the Neural Engine model and loads it when it
// is installed. The model is fixed while the switch is on.
func (a *app) setMeetingANEModel(id string) {
	if a.prefs.Features.Meeting.PowerSaving {
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.PowerSavingModel = id })
	a.downloadMeetingANENeeds()
	a.warmMeetingANE()
}

// dropMeetingANE lets go of a Neural Engine model that is about to be
// deleted: with the chosen one, the mode turns off and its engine closes.
func (a *app) dropMeetingANE(id string) {
	if id != aneModelID(a.prefs.Features.Meeting) {
		return
	}
	a.aneWanted = false
	if a.prefs.Features.Meeting.PowerSaving {
		a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.PowerSaving = false })
	}
	a.aneMu.Lock()
	e := a.aneEng
	a.aneEng = nil
	a.aneMu.Unlock()
	if e != nil {
		e.Close()
	}
	a.warm, a.aneWarming = aneWarm{}, nil
}

// meetingANEInstalled runs when the models change (modelsChanged). With the
// chosen model installed, it fetches Nemotron 3 if missing, and loads the
// engine when it is new: a download ended, Nemotron 3 arrived, or a delete
// failed. It turns the switch off when the model is gone.
func (a *app) meetingANEInstalled() {
	if a.models != nil && a.models.Installed(aneModelID(a.prefs.Features.Meeting)) {
		a.downloadMeetingANENeeds()
		e := a.aneEngine()
		a.aneMu.Lock()
		fresh := e != nil && e != a.aneWarmed && e != a.aneFailed
		a.aneMu.Unlock()
		if fresh && a.aneWarming != e {
			a.warmMeetingANE()
		}
	}
	a.checkPowerSaving()
}

// downloadMeetingANENeeds fetches Nemotron 3 when the chosen Neural Engine
// model is installed without it: another ActNow app's copy is claimed, else
// it is downloaded. It
// tries once per launch, so its modelsChanged cannot call it again and again.
func (a *app) downloadMeetingANENeeds() {
	if a.aneNeedsTried || a.models == nil || !a.models.Installed(aneModelID(a.prefs.Features.Meeting)) || a.models.Installed(models.AuxNemotronDiar) {
		return
	}
	for _, m := range aneModels() {
		if a.modelStatus[m.ID].Downloading {
			return // its download brings Nemotron 3 too
		}
	}
	d := a.modelStatus[models.AuxNemotronDiar]
	if d.Downloading {
		return
	}
	a.aneNeedsTried = true
	if d.OnDisk {
		a.useModel(models.AuxNemotronDiar)
		return
	}
	a.downloadModel(models.AuxNemotronDiar)
}

// meetingANEASR is a track's recognition on the Neural Engine: live and
// final, in the meeting's language; the model takes no prompt or terms.
func (a *app) meetingANEASR(e *ane.Engine) meeting.TrackASR {
	l := a.meetingLang()
	ta := meeting.TrackASR{Caps: e.Caps(), Streamer: e, File: e, Lang: l}
	ta.StreamReq.Lang = l
	ta.Pieces, _ = e.Pieces(ta.StreamReq.PieceTuning)
	// Each refresh recognises the open sentence again: captions follow its pieces.
	ta.SentencePieces = true
	ta.Script = meetingScript(a.prefs, i18n.Locale(), readingLanguages())
	// Silero runs in voxtnew-ane, so the meeting uses nothing on the GPU.
	ta.OwnVAD = true
	if e.Diar != "" {
		ta.Stereo = e.Stereo()
	}
	return ta
}

// holdMeetingANE keeps voxtnew-ane up while a meeting is active, so pauses
// and mode changes keep its speakers' numbers (ane.Engine.Hold).
func (a *app) holdMeetingANE(active bool) {
	var want *ane.Engine
	if active {
		want = a.meetingANE()
	}
	if want == a.aneHeld {
		return
	}
	if a.aneHeld != nil {
		a.aneHeld.Hold(false)
	}
	if want != nil {
		want.Hold(true)
	}
	a.aneHeld = want
}

// closeMeetingANE stops voxtnew-ane as the app quits.
func (a *app) closeMeetingANE() {
	a.aneMu.Lock()
	defer a.aneMu.Unlock()
	if a.aneEng != nil {
		a.aneEng.Close()
	}
}

func (a *app) meetingLog(level core.Severity, msg string) {
	a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: level, Message: msg})
}
