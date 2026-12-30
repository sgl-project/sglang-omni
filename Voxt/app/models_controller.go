package main

import (
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// modelsState is the local models and the state of Settings → Speech models.
type modelsState struct {
	modelsLocalUI
	local local.Services
	// localLib is the Library under local (nil when tests swap in fakes):
	// a deletion unloads the model through it first.
	localLib *local.Library
	// modelQueue orders user ASR/LLM calls ahead of meeting background work.
	modelQueue *local.Queue
	// dictation lists System dictation while the helper can recognise
	// (helperChanged).
	dictation *dictation.Services
	models    *models.Manager
	// modelStatus is each catalogue model's status, as modelsChanged
	// last read it.
	modelStatus map[string]models.Status
	// modelDeciding is the model whose deletion is being weighed (the
	// family's files read off the main thread).
	modelDeciding string
	modelView     modelsViewState
	modelViewKey  string
}

// openModels reads the models on disk and sets up the local models,
// then the sidebar's card.
func (a *app) openModels() {
	if a.models == nil {
		a.models = models.Open(a.managerOptions(func() { a.post(a.modelsChanged) }))
	}
	if a.local == nil {
		if a.modelQueue == nil {
			a.modelQueue = local.NewQueue()
		}
		base := newLocalServices(a)
		a.localLib, _ = base.(*local.Library)
		if a.localLib != nil {
			a.localLib.SetQueue(a.modelQueue)
		}
		a.dictation = dictation.NewServices(base, uitext.ModelName)
		a.local = a.withRemote(a.dictation) // remote_link.go
	}
	a.readModelStatus()
	a.checkModels() // shell_notices.go
}

// readModelStatus copies the statuses (memory only), and says which
// models were installed since the last copy.
func (a *app) readModelStatus() (installed []string) {
	next := map[string]models.Status{}
	for _, m := range models.Catalog() {
		s := a.models.Status(m.ID)
		if s.Installed && a.modelStatus != nil && !a.modelStatus[m.ID].Installed {
			installed = append(installed, m.ID)
		}
		next[m.ID] = s
	}
	a.modelStatus = next
	return installed
}

// modelsChanged takes the models' statuses after a change (a download's
// progress, its end, a deletion).
func (a *app) modelsChanged() {
	before := a.modelStatus
	speech := false
	for _, id := range a.readModelStatus() {
		m, _ := models.Lookup(id)
		if id != a.speakersWanted && (m.Kind == models.ASR || m.Kind == models.LLM) {
			a.toast(i18n.T("%s is installed.", uitext.ModelName(id)))
		}
		speech = speech || m.Kind == models.ASR || m.Kind == models.Draft || m.Kind == models.VAD
	}
	if speech && omniWarmOnInstall && !a.meetingActive() && !a.sess.State.Live() {
		// A first load compiles the GPU kernels (minutes with CUDA): it
		// starts when the download ends, but does not retire the model of a
		// meeting or session going on.
		a.warmSpeech()
	}
	a.meetingSpeakersInstalled()
	for id, s := range a.modelStatus {
		if before[id].Installed != s.Installed {
			a.storageInvalidated() // Settings → Storage measures again
		}
	}
	a.checkModels()
	a.speechMayBeReady()    // sglive_run.go
	a.meetingANEInstalled() // meeting_ane.go: load the chosen model once installed
	if a.shownPath() == modelsPath {
		a.readModelMemory() // models_memory.go: a deleted model was unloaded
	}
}

// downloadModel starts downloading model id (and the models it needs).
func (a *app) downloadModel(id string) {
	m := a.models
	a.async(func() {
		m.Download(id) // a failure is the status's
		a.post(a.modelsChanged)
	})
}

// cancelModel stops model id's download.
func (a *app) cancelModel(id string) {
	m := a.models
	a.async(func() { m.Cancel(id) })
}

// installed is kind's installed models, the recommended one first
// (memory only).
func (a *app) installed(kind local.Kind) []local.Model {
	if a.local == nil {
		return nil
	}
	return a.local.Installed(kind)
}

// featureModel is the model a feature uses of kind, and whether one is
// installed that serves it.
func (a *app) featureModel(kind local.Kind, feature string) (local.Model, bool) {
	return chooseFeatureModel(a.prefs, a.installed(kind), kind, feature)
}

func chooseFeatureModel(prefs settings.Settings, installed []local.Model, kind local.Kind, feature string) (local.Model, bool) {
	f := featureOf(prefs, feature)
	want := f.ASR
	if kind == local.LLM {
		want = f.LLM
	}
	want = strings.TrimSpace(want)
	ready := local.ForFeature(installed, feature)
	if kind == local.ASR && want == "" {
		ready = automaticSpeech(prefs, ready)
	}
	selected, ok := local.Choose(ready, want)
	// A named speech model that is not installed is not stood in for by a
	// remote speech service (local.Choose falls back to the first in the
	// list): the audio would leave the computer. As in Services.ASR.
	if _, remote := providers.LookupSpeech(selected.ID); kind == local.ASR && ok && want != "" && selected.ID != want && remote {
		return local.Model{}, false
	}
	if kind != local.LLM || !ok || want == "" || selected.ID == want {
		return selected, ok
	}
	if kind == local.LLM && feature == hotkey.Translate {
		fallback := strings.TrimSpace(prefs.Features.Translate.Fallback)
		selected, ok = local.Choose(ready, fallback)
		if fallback != "" && ok && selected.ID == fallback {
			return selected, true
		}
	}
	return local.Model{}, false
}

// automaticSpeech is installed's speech models for a feature left on
// Automatic: automaticSpeechFor the main language.
func automaticSpeech(prefs settings.Settings, installed []local.Model) []local.Model {
	return automaticSpeechFor(session.MainLanguage(prefs, i18n.Locale()), installed)
}

// automaticSpeechFor is installed's speech models for a feature left on
// Automatic and spoken to in main: a model whose catalogue spec knows
// languages main is not among goes, so Automatic never lands on a model
// that cannot recognise it (MOSS-Transcribe-Diarize knows Chinese and
// English only, #4067). A model without language data stays, an empty
// main keeps everything, and an explicit choice never comes here. A
// remote speech service goes too while any on-device model is installed:
// Automatic uses one only when the user chose it or no local model is
// installed (providers.Services' contract), and the gate does not change
// that by removing the local entries.
func automaticSpeechFor(main string, installed []local.Model) []local.Model {
	if main == "" {
		return installed
	}
	out := make([]local.Model, 0, len(installed))
	for _, m := range installed {
		spec, ok := omni.Lookup(m.ID)
		if !ok || len(spec.Languages) == 0 {
			out = append(out, m)
			continue
		}
		if _, fit := lang.Match(spec.Languages, main); fit {
			out = append(out, m)
		}
	}
	if slices.ContainsFunc(installed, onDeviceSpeech) {
		out = slices.DeleteFunc(out, isRemoteSpeech)
	}
	return out
}

// isRemoteSpeech says whether m is a remote speech service; System
// dictation and the local models are not.
func isRemoteSpeech(m local.Model) bool {
	_, remote := providers.LookupSpeech(m.ID)
	return remote
}

// onDeviceSpeech says whether m is an on-device speech model (System
// dictation included), for the remote-services contract.
func onDeviceSpeech(m local.Model) bool { return !isRemoteSpeech(m) }

// usedBy says which features use model id of kind now, as Voxt 1.x's
// model list did ("Used by Transcribe · Rewrite"), "" for none. A
// language model serves Transcribe only while its clean-up is on.
func (a *app) usedBy(kind local.Kind, id string) string {
	return modelsUsedBy(i18n.CurrentTranslator(), a.prefs, a.installed(local.ASR), a.installed(local.LLM), kind, id)
}

// featurePart is a feature's part of the settings (hotkey.Transcribe…),
// the one place that maps a feature to it.
func featurePart(s *settings.Settings, feature string) *settings.Feature {
	switch feature {
	case hotkey.Translate:
		return &s.Features.Translate.Feature
	case hotkey.Rewrite:
		return &s.Features.Rewrite.Feature
	case hotkey.Meeting:
		return &s.Features.Meeting.Feature
	}
	return &s.Features.Transcribe.Feature
}

func featureOf(s settings.Settings, feature string) settings.Feature {
	return *featurePart(&s, feature)
}

// setFeatureModel sets the model of kind a feature uses ("": the first
// installed).
func setFeatureModel(s *settings.Settings, kind local.Kind, feature, id string) {
	if kind == local.ASR {
		featurePart(s, feature).ASR = id
	} else {
		featurePart(s, feature).LLM = id
	}
}

// modelHidden says whether the user hid speech model id from the
// features' menus: a model in use never is.
func (a *app) modelHidden(id string) bool {
	return slices.Contains(a.prefs.Models.Hidden, id) && a.usedBy(local.ASR, id) == ""
}

func (a *app) modelShown(model models.Model) bool {
	return modelShown(model, a.modelStatus[model.ID])
}

// keepIdle is the idle time of the speech models' servers that m sets.
func keepIdle(m settings.Models) time.Duration {
	if d, auto := m.KeepFor(); !auto {
		return d
	}
	return omni.DefaultIdleTimeout
}

// keepSetting is the saved choice (goroutine-safe: the runtimes are made
// on sessions' goroutines).
func (a *app) keepSetting() settings.Models {
	if a.settings == nil {
		return settings.Models{}
	}
	return a.settings.Get().Models
}

// applyKeepLoaded gives the running servers m's idle time
// (settingsChanged).
func (a *app) applyKeepLoaded(m settings.Models) {
	idle := keepIdle(m)
	a.async(func() {
		a.omniMu.Lock()
		rt := a.omniRT
		a.omniMu.Unlock()
		if rt != nil {
			rt.SetIdleTimeout(idle)
		}
	})
}

func (a *app) setModelsKeepLoaded(value string) {
	a.updateSettings(func(s *settings.Settings) { s.Models.KeepLoaded = value })
}

// offersKeepResident: only MLX's Metal servers can keep their weights from
// being swapped out. A variable, so tests can offer it on every system.
var offersKeepResident = func() bool { return runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" }

// applyKeepResident gives m's choice to the servers started from now on; a
// running one, which may be in use, keeps the one it started with
// (settingsChanged).
func (a *app) applyKeepResident(m settings.Models) {
	a.async(func() {
		a.omniMu.Lock()
		rt := a.omniRT
		a.omniMu.Unlock()
		if rt != nil {
			rt.SetKeepResident(m.KeepResident && offersKeepResident())
		}
	})
}

func (a *app) setModelsKeepResident(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Models.KeepResident = on })
}

func (a *app) modelsPageModel() modelsViewState {
	input := a.modelsViewStateInput()
	if key := modelsViewCacheKey(input, i18n.Locale()); key != a.modelViewKey {
		a.modelView = buildModelsViewState(i18n.CurrentTranslator(), input)
		a.modelViewKey = key
	}
	return a.modelView
}

func (a *app) modelsViewStateInput() modelsViewStateInput {
	return modelsViewStateInput{
		Catalog: models.Catalog(), Status: a.modelStatus, Memory: a.modelMem,
		Settings: a.prefs, InstalledASR: a.installed(local.ASR), InstalledLLM: a.installed(local.LLM),
		ModelAsk: a.modelAsk, ModelAskFree: a.modelAskFree, ModelShared: a.modelShared, ModelDeciding: a.modelDeciding,
		NetworkOpen: a.netOpen, NetworkForm: a.netForm,
		Assignment: a.assignmentStateInput(), SpeechContextUnused: a.speechContextUnused(),
		NoRuntime: a.runtimeKnown && !a.runtimeOK, NeuralEngine: a.aneBinFound(),
		OffersKeepResident: offersKeepResident(),
	}
}

// speechContextUnused says that Transcribe, Translate and Rewrite all use
// a local speech model that takes no context (MOSS-Transcribe-Diarize,
// Whisper…), so a speech context would reach none of them (#4067).
func (a *app) speechContextUnused() bool {
	for _, f := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite} {
		m, ok := a.featureModel(local.ASR, f)
		if !ok {
			return false
		}
		spec, curated := omni.Lookup(m.ID)
		if !curated || spec.ASR == nil || spec.ASR.ContextTerms > 0 {
			return false
		}
	}
	return true
}

// assignmentStateInput is the Apply to dialog's state, nil while it is
// closed.
func (a *app) assignmentStateInput() *modelAssignmentStateInput {
	assign := a.modelsLocalUI.assign
	if !assign.open {
		return nil
	}
	_, remote := a.setupOf(assign.kind, assign.id)
	unready := map[string]string{}
	for _, feature := range assignmentFeatures {
		id := assignmentModelID(&a.prefs, assign.kind, feature)
		unready[id] = a.unreadyModelText(assign.kind, id)
	}
	return &modelAssignmentStateInput{
		Kind: assign.kind, ID: assign.id, Installed: a.installed(assign.kind), Settings: a.prefs,
		Selected: assign.selected, Remote: remote, Unready: unready, SGLiveSupported: a.sgliveAssignmentSupported(assign.id),
	}
}

// unreadyModelText is a model's name and what it lacks, for one that is
// chosen but cannot be used now.
func (a *app) unreadyModelText(kind local.Kind, id string) string {
	translator := i18n.CurrentTranslator()
	name := uitext.ModelNameFor(translator, id)
	if _, ok := models.Lookup(id); ok && !a.modelStatus[id].Installed {
		return uitext.JoinFor(translator, name, translator.T("Not downloaded"))
	}
	service := lookupService(kind, id)
	if name != id || service.name == id {
		return name
	}
	setup, configured := a.setupOf(kind, id)
	missing := ""
	if configured {
		missing = a.setupMissing(kind, setup)
	}
	card := buildRemoteProviderCardState(translator, remoteServiceStateInput{Service: service, Setup: setup, Configured: configured, Missing: missing})
	if configured && missing == "" {
		return card.Name
	}
	return uitext.JoinFor(translator, card.Name, card.StatusText)
}

type speechContextState struct {
	text, seen string
	dirty      bool
	seq        int
}
