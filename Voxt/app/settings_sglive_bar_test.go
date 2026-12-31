package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const sgliveSectionPath = "/settings/sglive"

// countedKeys counts how often a key is read.
type countedKeys struct {
	memKeys
	reads int
}

func (k *countedKeys) Get(id string) (string, error) {
	k.reads++
	return k.memKeys.Get(id)
}

// newSGLiveApp is a Voxt that contains SGLive, switched on, with saved
// services. Every model passes the picture check until the test says otherwise.
func newSGLiveApp(t *testing.T) (*app, *ui.Tester, *countedKeys, *fakeSGLive) {
	t.Helper()
	shipSGLive(t)
	fake := &fakeSGLive{speech: "asr.fixture", speechName: "Fixture Speech", ready: true}
	replaceSGLive(t, fake)
	replacePictureTest(t, func(context.Context, settings.Provider, string) providers.TestResult { return providers.TestResult{} })
	a, _, tt := newTestApp(t)
	keys := &countedKeys{memKeys: memKeys{m: map[string]string{
		"llm.openai": "sk-openai-1234567890", "llm.anthropic": "sk-anthropic-1234567890", "llm.xai": "sk-xai-1234567890",
	}}}
	a.keys = keys
	a.updateSettings(func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "openai", Model: "my-own-model"})
		providers.Put(s, settings.Provider{ID: "anthropic"})
		providers.Put(s, settings.Provider{ID: "gemini"})                      // no key
		providers.Put(s, settings.Provider{ID: "codex"})                       // signs in
		providers.Put(s, settings.Provider{ID: "xai", APIFormat: "responses"}) // another API
		providers.Put(s, settings.Provider{ID: "ollama"})                      // needs no key
		s.Features.Transcribe.LLM = "openai"
	})
	a.keyMasks["llm.codex"] = "someone@example.org"
	tt.SetSize(windowWidth, 1400)
	a.setSGLiveOn(true)
	a.navigate(sgliveSectionPath)
	frames(tt)
	return a, tt, keys, fake
}

func replacePictureTest(t *testing.T, test func(context.Context, settings.Provider, string) providers.TestResult) {
	t.Helper()
	previous := runPictureTest
	runPictureTest = func(ctx context.Context, p settings.Provider, key string, _ *http.Client) providers.TestResult {
		return test(ctx, p, key)
	}
	t.Cleanup(func() { runPictureTest = previous })
}

func sgliveSaved(a *app) settings.SGLive { return a.settings.Get().Features.SGLive }

func TestSGLiveSwitch(t *testing.T) {
	a, tt, _, fake := newSGLiveApp(t)
	if !sgliveSaved(a).On || len(fake.opened) != 0 || !has(tt, "It works on your real screen.") {
		t.Fatalf("on: %+v, opened %v", sgliveSaved(a), fake.opened)
	}
	if err := tt.ClickControl("Use SGLive"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if sgliveSaved(a).On || fake.closed != 1 || has(tt, "Add an LLM…") || has(tt, "Not set") || has(tt, "First choose a model.") {
		t.Fatalf("off: %q", tt.Texts())
	}
	sgliveShipped = func() bool { return false }
	if a.setSGLiveOn(true); sgliveSaved(a).On {
		t.Fatal("turned on without SGLive")
	}
	a.dialogCache.valid = false // a Voxt never gains or loses SGLive while it runs
	if state := a.settingsDialogModel(a.now()); slices.ContainsFunc(state.Sections, func(s settingsDialogSectionViewState) bool { return s.ID == "sglive" }) {
		t.Fatal("a section without SGLive")
	}
}

func TestSGLiveModelList(t *testing.T) {
	a, tt, keys, _ := newSGLiveApp(t)
	reads := keys.reads
	state := a.sgliveSettingsModel()
	var labels []string
	for _, option := range state.Models {
		labels = append(labels, option.Label)
	}
	for _, want := range []string{"OpenAI · my-own-model", "OpenAI · gpt-4.1", "Anthropic · claude-opus-5-5", "Ollama · gemma3"} {
		if !slices.Contains(labels, want) {
			t.Errorf("no %s in %q", want, labels)
		}
	}
	for _, label := range labels {
		if service, _, _ := strings.Cut(label, " · "); !slices.Contains([]string{"OpenAI", "Anthropic", "Ollama"}, service) {
			t.Errorf("%s cannot work", label)
		}
	}
	if data, _ := json.Marshal(state); keys.reads != reads || strings.Contains(string(data), "sk-") {
		t.Fatalf("the list read a key (%d reads) or shows one", keys.reads-reads)
	}

	if err := tt.ClickControl("Model"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Anthropic · claude-opus-5-5")
	s := a.settings.Get()
	if s.Features.SGLive.Model != fixtureClaude || s.Features.Transcribe.LLM != "openai" || s.Features.TaskModel != (settings.TaskModel{}) {
		t.Fatalf("chosen %+v, clean-up %s, tasks %+v", s.Features.SGLive.Model, s.Features.Transcribe.LLM, s.Features.TaskModel)
	}
	if p, _ := providers.Setup(s, "anthropic"); p.Model != "" {
		t.Fatalf("the service's own model became %q", p.Model)
	}

	a.allowSGLiveScreen()
	if !a.sgliveSettingsModel().CanOpen {
		t.Fatal("not ready to open")
	}
	a.updateSettings(func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "anthropic", Endpoint: "https://elsewhere.example/v1"})
	})
	if state := a.sgliveSettingsModel(); state.ModelProblem == "" || state.CanOpen || state.Screen != nil {
		t.Fatalf("the key could go to a changed address: %+v", state)
	}
}

// TestSGLiveNoUsableService: a service can be ready for Voxt and still be none for SGLive.
func TestSGLiveNoUsableService(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	for _, p := range []settings.Provider{{ID: "codex"}, {ID: "custom", Endpoint: "http://192.168.1.20:8000/v1", Model: "sees-well"}} {
		a.keyMasks["llm.custom"] = "masked"
		a.updateSettings(func(s *settings.Settings) {
			s.Providers.LLM = nil
			providers.Put(s, p)
		})
		frames(tt)
		if ready := providers.Ready(a.prefs, func(id string) bool { return a.hasKey(local.LLM, id) }); len(ready) != 1 {
			t.Fatalf("%s is not ready: %+v", p.ID, ready)
		}
		if len(a.sgliveSettingsModel().Models) != 0 || !has(tt, "No LLM service is ready that SGLive can use.") || !has(tt, "https address") || !has(tt, "ChatGPT sign-in does not work here.") {
			t.Errorf("%s: %q", p.ID, tt.Texts())
		}
	}
}

func TestSGLiveModelCheck(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	chosen := func() settings.TaskModel { return sgliveSaved(a).Model }
	var result providers.TestResult
	var tested settings.Provider
	var during func(context.Context)
	replacePictureTest(t, func(ctx context.Context, p settings.Provider, key string) providers.TestResult {
		if key != "sk-"+p.ID+"-1234567890" {
			t.Errorf("%s was tested with another key", p.ID)
		}
		tested = p
		if act := during; act != nil {
			during = nil
			act(ctx)
		}
		return result
	})

	result = providers.TestResult{Latency: time.Second}
	during = func(context.Context) {
		frames(tt)
		if !has(tt, "Checking whether gpt-4.1 can see pictures…") || chosen().Provider != "" {
			t.Errorf("while the check runs: chosen %+v, %q", chosen(), tt.Texts())
		}
	}
	a.setSGLiveModel("openai gpt-4.1")
	frames(tt)
	if chosen() != fixtureOpenAI || tested.Model != "gpt-4.1" || tested.Endpoint != fixtureOpenAI.BaseURL || has(tt, "can see pictures") {
		t.Fatalf("chosen %+v, tested %+v, %q", chosen(), tested, tt.Texts())
	}

	for _, tc := range []struct{ code, want string }{
		{llm.CodeNetwork, "No connection to Anthropic, so SGLive cannot use claude-opus-5-5"},
		{llm.CodeAuth, "Anthropic refused the API key"},
		{llm.CodeNoImages, "claude-opus-5-5 cannot see pictures"},
		{llm.CodeBadRequest, "This does not mean that claude-opus-5-5 cannot see pictures"},
		{llm.CodeModelNotFound, "Anthropic does not have claude-opus-5-5"},
		{llm.CodeEmpty, "claude-opus-5-5 gave an empty answer"},
		{llm.CodeTimeout, "claude-opus-5-5 gave no answer within 45 seconds"},
	} {
		result = providers.TestResult{Latency: 45 * time.Second, Err: &llm.Error{Code: tc.code, Params: map[string]string{"detail": "sk-anthropic-1234567890"}}}
		a.setSGLiveModel("anthropic claude-opus-5-5")
		frames(tt)
		if !has(tt, tc.want) || chosen() != fixtureOpenAI {
			t.Fatalf("%s: chosen %+v, %q", tc.code, chosen(), tt.Texts())
		}
		if data, _ := json.Marshal(a.sgliveSettingsModel()); strings.Contains(string(data), "sk-") {
			t.Fatalf("%s: the page has the key", tc.code)
		}
	}
	if log := a.logs.Tail(1, "app"); len(log) != 1 || !strings.Contains(log[0].Message, "[key]") {
		t.Fatalf("the log of a failure: %+v", log)
	}
	for _, entry := range a.logs.Tail(100, "app") {
		if strings.Contains(entry.Message, "sk-") {
			t.Fatalf("the log has the key: %s", entry.Message)
		}
	}

	result = providers.TestResult{Latency: 13400 * time.Millisecond}
	click(t, tt, "Try again")
	if chosen() != fixtureClaude || !has(tt, "took 14 seconds to answer") {
		t.Fatalf("a slow answer: %+v, %q", chosen(), tt.Texts())
	}

	// A choice during the check cancels it, and its late result says nothing.
	during = func(ctx context.Context) {
		a.setSGLiveModel("anthropic claude-sonnet-5-5")
		if !errors.Is(ctx.Err(), context.Canceled) {
			t.Error("the first check goes on")
		}
	}
	a.setSGLiveModel("openai gpt-4.1")
	if check := a.pictureCheck; chosen().Model != "claude-sonnet-5-5" || check == nil || check.model.Model != "claude-sonnet-5-5" {
		t.Fatalf("the late result won: %+v", chosen())
	}
	during = func(context.Context) {
		a.updateSettings(func(s *settings.Settings) {
			providers.Put(s, settings.Provider{ID: "openai", Endpoint: "https://elsewhere.example/v1"})
		})
	}
	a.setSGLiveModel("openai gpt-4.1")
	frames(tt)
	if chosen().Provider != "anthropic" || !has(tt, "OpenAI was changed during the check") {
		t.Fatalf("chosen after its address changed: %+v", chosen())
	}
	during = func(context.Context) { a.setSGLiveOn(false) }
	a.setSGLiveModel("anthropic claude-opus-5-5")
	if a.pictureCheck != nil || chosen().Model != "claude-sonnet-5-5" {
		t.Fatalf("switched off, and the check chose %+v", chosen())
	}
}

func TestSGLiveConsents(t *testing.T) {
	a, tt, _, fake := newSGLiveApp(t)
	if state := a.sgliveSettingsModel(); state.Screen != nil || state.Hearing != nil {
		t.Fatalf("asks before there is a model: %+v", state)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = true }) // of the tasks
	fake.speech, fake.speechName, fake.cloud = "openai", fixtureSpeechName, true
	a.setSGLiveModel("openai gpt-4.1")
	frames(tt)
	for _, want := range []string{
		"OpenAI · gpt-4.1", fixtureOpenAI.BaseURL, "pictures of your whole screen", "click and type", "can miss one",
		fixtureSpeechName, "https://api.openai.com/v1/audio/transcriptions", "everything it hears is sent to this service",
	} {
		if !has(tt, want) {
			t.Errorf("no %q in %q", want, tt.Texts())
		}
	}
	if has(tt, "on this Mac.") {
		t.Error("a remote service counts as this Mac")
	}
	agreed := func(screen, hearing bool) {
		t.Helper()
		if s, h := a.sgliveAgreed(); s != screen || h != hearing {
			t.Fatalf("agreed to the screen %t, to the sound %t; want %t, %t", s, h, screen, hearing)
		}
		if open := a.sgliveSettingsModel().CanOpen; open != (screen && hearing) {
			t.Fatalf("can open: %t", open)
		}
	}
	allow := func(what string) {
		t.Helper()
		if err := tt.ClickControl("Allow: What SGLive sends to " + what); err != nil {
			t.Fatal(err)
		}
		frames(tt)
	}
	agreed(false, false)
	allow("the model")
	agreed(true, false)
	allow("the speech service")
	agreed(true, true)

	a.updateSettings(func(s *settings.Settings) {
		providers.PutSpeech(s, settings.Provider{ID: "openai", Endpoint: "https://user:secret@speech.example/v1?key=secret"})
	})
	agreed(true, false)
	if data, _ := json.Marshal(a.sgliveSettingsModel()); strings.Contains(string(data), "secret") || !strings.Contains(string(data), "https://speech.example/v1") {
		t.Fatalf("the address of the speech service: %s", data)
	}
	frames(tt)
	allow("the speech service")
	a.updateSettings(func(s *settings.Settings) {
		providers.PutSpeech(s, settings.Provider{ID: "groq", Endpoint: "https://speech.example/v1"})
	})
	fake.speech = "groq" // another service at the same address
	agreed(true, false)
	fake.speech, fake.cloud = "asr.fixture", false
	agreed(true, true)
	a.setSGLiveModel("ollama gemma3")
	agreed(false, true)
	if state := a.sgliveSettingsModel(); state.Hearing != nil || !strings.Contains(state.Screen.Text, platformText("a server on this Mac")) {
		t.Fatalf("a model and a recognizer on this Mac: %+v", state)
	}
}

func TestSGLiveOpenButton(t *testing.T) {
	a, tt, _, fake := newSGLiveApp(t)
	fake.ready, fake.speechName = false, ""
	next := func(want string) {
		t.Helper()
		frames(tt)
		if !has(tt, want) {
			t.Fatalf("no %q in %q", want, tt.Texts())
		}
		if a.openSGLiveBar(); len(fake.opened) != 0 {
			t.Fatal("opened too early")
		}
	}
	next("First choose a model.")
	a.setSGLiveModel("openai gpt-4.1")
	next("First set up a speech model.")
	if !has(tt, "SGLive needs a speech model to hear you.") {
		t.Fatalf("no way to a speech model: %q", tt.Texts())
	}
	fake.speechName = "Fixture Speech"
	next("This speech model is not ready.")
	fake.ready = true
	next("First read and allow what SGLive sends.")
	if has(tt, "Speech model") {
		t.Fatalf("a row for a speech model that is ready: %q", tt.Texts())
	}
	a.allowSGLiveScreen()
	frames(tt)
	if err := tt.ClickControl("Open SGLive"); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fake.opened, []bool{false}) {
		t.Fatalf("opened with the microphone %v", fake.opened)
	}
	for _, tc := range []struct {
		view  sgliveView
		wants []string
	}{
		{sgliveView{Phase: sgliveStarting}, []string{"Starting…"}},
		{sgliveView{Phase: sgliveOpen}, []string{"The microphone is off."}},
		{sgliveView{Phase: sgliveOpen, Mic: true}, []string{"The microphone is on."}},
		{sgliveView{Phase: sgliveFailed, Problem: "It ended."}, []string{"SGLive stopped.", "It ended.", "Try again"}},
		{sgliveView{Phase: sgliveStarting, Problem: "It waits.", Missing: proto.PermissionInputMonitoring}, []string{"Starting…", "It waits.", "Input Monitoring", "Not allowed", "Open System Settings"}},
		{sgliveView{Problem: "It is missing.", Missing: proto.PermissionScreenRecording}, []string{"It is missing.", "Screen Recording", "Check in System Settings", "Open System Settings"}},
		{sgliveView{Problem: "Voxt was updated."}, []string{"Voxt was updated."}},
	} {
		fake.view = tc.view
		frames(tt)
		if tc.view.Missing == "" && has(tt, "Open System Settings") {
			t.Errorf("%+v: a permission in %q", tc.view, tt.Texts())
		}
		for _, want := range tc.wants {
			if !has(tt, want) {
				t.Errorf("%+v: no %q in %q", tc.view, want, tt.Texts())
			}
		}
	}
}

func TestSGLiveShortcutSetting(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	press := func(from string, mods ui.Modifiers, key ui.Key) {
		t.Helper()
		if err := tt.ClickControl("SGLive " + from); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		tt.Key(mods, key)
		frames(tt)
	}
	press("Not set", ui.Ctrl|ui.Alt, ui.KeyV)
	if s := sgliveSaved(a).Shortcut; s.Keys != "" || !has(tt, "Used by Paste the last result") {
		t.Fatalf("took the keys of another feature: %+v, %q", s, tt.Texts())
	}
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyJ)
	frames(tt)
	if s := sgliveSaved(a).Shortcut; s != (settings.Hotkey{Keys: "Control+Option+J", Trigger: settings.TriggerTap}) || a.keyRec.ID != "" {
		t.Fatalf("saved %+v", s)
	}
	listed := func() bool {
		return slices.ContainsFunc(a.shortcutsSettingsModel().Rows, func(row settingsShortcutRowViewState) bool { return row.Feature == hotkey.SGLive })
	}
	if !listed() {
		t.Fatal("not in Settings → Shortcuts")
	}
	press(uitext.HotkeyText("Control+Option+J"), 0, ui.KeyBackspace)
	if s := sgliveSaved(a).Shortcut; s.Keys != "" || a.sgliveSettingsModel().Key.Text != "Not set" {
		t.Fatalf("cleared: %+v", s)
	}

	// Written by hand into the settings: keys of another feature go, keys of macOS stay with a warning.
	byHand := func(keys string) {
		a.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Shortcut.Keys = keys })
		frames(tt)
	}
	if byHand("Control+Option+V"); sgliveSaved(a).Shortcut.Keys != "" || a.prefs.Features.PasteLast.Keys != "Control+Option+V" {
		t.Fatalf("two features have the same keys: %+v", sgliveSaved(a).Shortcut)
	}
	byHand("Command+Space")
	if problems := a.sgliveSettingsModel().Problems; len(problems) != 1 || !has(tt, problems[0]) || !strings.Contains(problems[0], i18n.Platform("Spotlight", "input language")) {
		t.Fatalf("the problem is not shown: %q", problems)
	}
	if a.setSGLiveOn(false); listed() {
		t.Fatal("in Settings → Shortcuts while SGLive is off")
	}
}

// TestSGLiveModelIsCheckedOnItsOwnWay: a model that only the proxy set in Voxt reaches
// is not chosen, since SGLive does not use that proxy.
func TestSGLiveModelIsCheckedOnItsOwnWay(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	previousProxy, previousTest := systemProxy, runPictureTest
	t.Cleanup(func() { systemProxy, runPictureTest = previousProxy, previousTest })
	systemProxy = func(*http.Request) (*url.URL, error) { return nil, nil }
	a.remoteHTTP.Store(models.NewHTTPClient(models.ProxyFor("http://proxy.example:3128", nil, systemProxy)))
	tested := false
	runPictureTest = func(_ context.Context, _ settings.Provider, _ string, client *http.Client) providers.TestResult {
		tested = true
		request, _ := http.NewRequest(http.MethodPost, "https://model.example/v1", nil) // a valid address
		if proxy, err := client.Transport.(*http.Transport).Proxy(request); proxy != nil || err != nil {
			t.Errorf("it goes through %v, %v", proxy, err)
		}
		return providers.TestResult{}
	}
	a.setSGLiveModel("openai gpt-4.1")
	frames(tt)
	if !tested {
		t.Error("it was not checked")
	}
}

// A notification of the first edit must not cancel a bar opened with the second.
func TestSGLiveOpensBeforeSettingsArrive(t *testing.T) {
	b := newBarApp(t, "")
	b.setSGLiveSteps(50)
	b.setSGLiveSteps(10)
	b.openSGLiveBar()
	b.pump("the bar to open or close", func() bool { return b.sgliveNow().Phase != sgliveStarting })
	if b.sgliveNow().Phase != sgliveOpen || b.sgliveSettingsModel().Steps != 10 || b.settings.Get().Features.SGLive.Steps() != 10 {
		t.Fatal("an earlier step limit replaced the last choice or closed the bar")
	}
	if err := b.settings.Update(t.Context(), func(s *settings.Settings) { s.Features.SGLive.MaxSteps = 100 }); err != nil {
		t.Fatal(err)
	}
	b.phase(sgliveClosed)
	if b.sgliveSettingsModel().Steps != 100 {
		t.Fatal("the last edit hid a subsequent change")
	}
	b.quit()
	b.noneLeft()
}

// failModelSave loses the model edit, but allows the following consent to save.
type failModelSave struct{ settings.Service }

func (s failModelSave) Update(ctx context.Context, edit func(*settings.Settings)) error {
	next := s.Get()
	edit(&next)
	if next.Features.SGLive.Model != barModel {
		return errors.New("could not write the model")
	}
	return s.Service.Update(ctx, edit)
}

func TestSGLiveConsentAfterFailedModelSave(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.ToldModel = settings.TaskModel{} })
	b.settings = failModelSave{b.settings}
	chosen := barModel
	chosen.Model = "another-model"
	b.updateSGLive(func(s *settings.SGLive) { s.Model = chosen })
	b.allowSGLiveScreen()
	b.pump("the save error", func() bool { return len(b.toasts) > 0 })
	b.pump("the saved model", func() bool { return b.prefs.Features.SGLive.Model == barModel })
	if b.settings.Get().Features.SGLive.ToldModel != (settings.TaskModel{}) {
		t.Fatal("consent went to the previous model")
	}
	if screen, _ := b.sgliveAgreed(); screen {
		t.Fatal("the old model has screen consent")
	}
}

// OnQuit runs after the UI loop stops, before the settings store closes.
func TestSGLiveSavesBeforeQuit(t *testing.T) {
	b := newBarApp(t, "")
	b.setSGLiveSteps(50)
	b.setSGLiveSteps(10)
	b.quitSGLive()
	saved, err := settings.Open(t.Context(), b.lib.store.Documents(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := saved.Get().Features.SGLive.Steps(); got != 10 {
		t.Fatalf("saved %d steps on quit, want 10", got)
	}
}
