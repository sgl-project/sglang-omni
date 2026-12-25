package main

import (
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

var (
	fixtureOpenAI = settings.TaskModel{Provider: "openai", BaseURL: "https://api.openai.com/v1", Model: "gpt-4.1"}
	fixtureClaude = settings.TaskModel{Provider: "anthropic", BaseURL: "https://api.anthropic.com/v1", Model: "claude-opus-5-5"}
)

const fixtureSpeechName = "OpenAI Transcribe · gpt-4o-transcribe"

// sgliveFixture is Settings → SGLive in a Voxt that contains it.
type sgliveFixture struct {
	off, noService, noSpeech bool
	cloud, chosen, agreed    bool
	notes                    bool
	check                    *pictureCheck
	view                     sgliveView
}

// shipSGLive makes this Voxt contain SGLive, which is not started.
func shipSGLive(t *testing.T) {
	t.Helper()
	previous := sgliveShipped
	sgliveShipped = func() bool { return true }
	t.Cleanup(func() { sgliveShipped = previous })
}

// fakeSGLive replaces what the settings ask of the running SGLive.
type fakeSGLive struct {
	view               sgliveView
	speech, speechName string
	cloud, ready       bool
	opened             []bool // with the microphone on or off
	closed             int
}

func replaceSGLive(t *testing.T, fake *fakeSGLive) {
	t.Helper()
	state, speech, open, shut := sgliveBarNow, sgliveHears, sgliveBarOpen, sgliveBarClose
	sgliveBarNow = func(*app) sgliveView { return fake.view }
	sgliveHears = func(*app) (string, string, bool, bool) { return fake.speech, fake.speechName, fake.cloud, fake.ready }
	sgliveBarOpen = func(_ *app, mic bool) { fake.opened = append(fake.opened, mic) }
	sgliveBarClose = func(*app) { fake.closed++ }
	t.Cleanup(func() { sgliveBarNow, sgliveHears, sgliveBarOpen, sgliveBarClose = state, speech, open, shut })
}

func (f sgliveFixture) apply(t *testing.T, a *app) {
	t.Helper()
	shipSGLive(t)
	fake := &fakeSGLive{view: f.view, speech: "fixture-speech", speechName: "Qwen3-ASR 1.7B", ready: true}
	switch {
	case f.cloud:
		fake.speech, fake.speechName, fake.cloud = "openai", fixtureSpeechName, true
	case f.noSpeech:
		fake.speech, fake.speechName, fake.ready = "", "", false
	}
	replaceSGLive(t, fake)
	if !f.noService {
		for _, id := range []string{"openai", "anthropic"} {
			providers.Put(&a.prefs, settings.Provider{ID: id})
			a.keyMasks[providers.Account(local.LLM, id)] = "masked"
		}
	}
	if f.notes {
		a.prefs.Audio.Devices, a.prefs.Network.Proxy = []string{"fixture-microphone"}, "http://127.0.0.1:7890"
		actnow.SetOwn(&a.prefs, actnow.KeyProxy, a.prefs.Network.Proxy)
	}
	s := &a.prefs.Features.SGLive
	s.On = !f.off
	if f.chosen {
		s.Model = fixtureOpenAI
	}
	if f.agreed {
		s.ToldModel, s.Shortcut = s.Model, settings.Hotkey{Keys: "Control+Option+S", Trigger: settings.TriggerTap}
		s.ToldRecognizer, s.ToldRecognizerAddress = fake.speech, a.cloudRecognizerAddress(fake.speech)
	}
	a.pictureCheck = f.check
}

func fixtureCheck(took time.Duration, code string) *pictureCheck {
	check := &pictureCheck{model: fixtureClaude, cancel: func() {}, result: providers.TestResult{Latency: took}}
	if code != "" {
		check.result.Err = &llm.Error{Code: code}
		check.detail = check.result.Err.Error()
	}
	return check
}

func sgliveFixtureScenarios() []meetingFixtureScenario {
	running, moved := fixtureCheck(0, ""), fixtureCheck(0, "")
	running.running, moved.moved = true, true
	passed, slow := fixtureCheck(time.Second, ""), fixtureCheck(14*time.Second, "")
	passed.model, slow.model = fixtureOpenAI, fixtureOpenAI
	var scenarios []meetingFixtureScenario
	for _, s := range []struct {
		name    string
		fixture sgliveFixture
	}{
		{"normal", sgliveFixture{chosen: true, agreed: true}},
		{"off", sgliveFixture{off: true}},
		{"no-service", sgliveFixture{noService: true}},
		{"no-model", sgliveFixture{}},
		{"no-speech-model", sgliveFixture{chosen: true, noSpeech: true}},
		{"checking", sgliveFixture{check: running}},
		{"passed", sgliveFixture{chosen: true, check: passed}},
		{"slow", sgliveFixture{chosen: true, check: slow}},
		{"service-changed", sgliveFixture{check: moved}},
		{"blind", sgliveFixture{chosen: true, check: fixtureCheck(time.Second, llm.CodeNoImages)}},
		{"no-connection", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeNetwork)}},
		{"key-refused", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeAuth)}},
		{"wrong-address", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeAddress)}},
		{"key-unread", sgliveFixture{check: &pictureCheck{model: fixtureClaude, cancel: func() {}, result: providers.TestResult{Err: errors.New("fixture: no keychain")}, detail: "fixture: no keychain"}}},
		{"no-such-model", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeModelNotFound)}},
		{"empty-answer", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeEmpty)}},
		{"refused", sgliveFixture{check: fixtureCheck(time.Second, llm.CodeBadRequest)}},
		{"no-answer", sgliveFixture{check: fixtureCheck(llm.SightTimeout, llm.CodeTimeout)}},
		{"consents", sgliveFixture{chosen: true, cloud: true}},
		{"allowed", sgliveFixture{chosen: true, cloud: true, agreed: true}},
		{"starting", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveStarting}}},
		{"open", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveOpen}}},
		{"listening", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveOpen, Mic: true}}},
		{"permission", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Problem: "Fixture: Screen Recording is missing.", Missing: proto.PermissionScreenRecording}}},
		{"waiting", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveStarting, Problem: "Fixture: allow Accessibility.", Missing: proto.PermissionAccessibility}}},
		{"notes", sgliveFixture{chosen: true, agreed: true, notes: true}},
		{"failed", sgliveFixture{chosen: true, agreed: true, view: sgliveView{Phase: sgliveFailed, Problem: "Fixture: SGLive ended."}}},
	} {
		scenario := newSettingsFixtureScenario("settings-sglive-"+s.name, "sglive")
		scenario.settings.sgliveBar = &s.fixture
		scenarios = append(scenarios, scenario)
	}
	return scenarios
}

func checkSGLiveFixtures(t *testing.T, locale string, fixtures map[string]meetingFixtureState) {
	t.Helper()
	checks, states := map[string]string{}, map[string]string{}
	for _, scenario := range sgliveFixtureScenarios() {
		state := requireSettingsDialogFixture(t, locale, fixtures, scenario.name).SGLive
		if check := state.Check; check != nil {
			if other := checks[check.Text]; other != "" {
				t.Errorf("%s: %s and %s say the same", locale, scenario.name, other)
			}
			checks[check.Text] = scenario.name
		}
		if state.On {
			states[state.Status+state.Next] = scenario.name
		}
	}
	if len(checks) != 13 || len(states) != 8 {
		t.Errorf("%s: %d texts of the picture check, want 13; %d states, want 8: %v", locale, len(checks), len(states), states)
	}
}
