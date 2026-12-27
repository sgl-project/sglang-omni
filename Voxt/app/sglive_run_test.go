package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const barKey = "sk-of-the-service"

var barModel = settings.TaskModel{Provider: "custom", BaseURL: "https://models.example/v1", Model: "sees-well"}

// barHelper keeps what the app asks the helper for SGLive.
type barHelper struct {
	helper.Supervisor
	mu      sync.Mutex
	allow   func(permission string) // the user, when macOS asked; nil: does nothing
	asked   []string
	follows []proto.ScreenFollowParams
}

func (h *barHelper) Call(ctx context.Context, id, method string, params any, notify func(proto.Message)) (json.RawMessage, error) {
	h.mu.Lock()
	allow := func(string) {}
	switch p := params.(type) {
	case proto.PermissionsRequestParams:
		if h.asked = append(h.asked, p.Permission); h.allow != nil {
			allow = h.allow
		}
		defer func() { allow(p.Permission) }()
	case proto.ScreenFollowParams:
		h.follows = append(h.follows, p)
	}
	h.mu.Unlock()
	return h.Supervisor.Call(ctx, id, method, params, notify)
}

func (h *barHelper) followed() []proto.ScreenFollowParams {
	h.mu.Lock()
	defer h.mu.Unlock()
	return slices.Clone(h.follows)
}

// barApp is an app that contains SGLive, a fake one, with all that it needs.
type barApp struct {
	*sessionApp
	gateway *sglivetest.Gateway
	helper  *barHelper
	heard   *fakeTranscriptions
	speech  *fakeLocal
	checks  atomic.Int32 // the requests that checked the model
	answer  atomic.Pointer[func() error]
}

func newBarApp(t *testing.T, mode string, change ...func(*settings.Settings)) *barApp {
	t.Helper()
	b := &barApp{gateway: sglivetest.NewGateway(t, mode)}
	t.Setenv(sgliveEnv, "")
	found := gatewayInApp
	gatewayInApp = func() (sglive.Gateway, bool) {
		return sglive.Gateway{Program: b.gateway.Program, ReadyWait: 5 * time.Second}, true
	}
	t.Cleanup(func() { gatewayInApp = found })
	b.modelAnswers(func() error { return nil })
	replacePictureTest(t, func(context.Context, settings.Provider, string) providers.TestResult {
		answer := *b.answer.Load()
		b.checks.Add(1)
		return providers.TestResult{Err: answer()}
	})
	_, models, heard := fileSetup(t, "open Notes", &fakeChat{})
	b.heard, b.speech = heard, models
	b.sessionApp = newSessionApp(t, "", func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "custom", Endpoint: "https://models.example/v1", Model: "for-clean-up"})
		s.Features.SGLive = settings.SGLive{On: true, Shortcut: settings.Hotkey{Keys: "Control+Option+S"}, Model: barModel, ToldModel: barModel}
		for _, fn := range change {
			fn(s)
		}
	}, models)
	b.keys = &memKeys{m: map[string]string{"llm.custom": barKey}}
	b.keyMasks["llm.custom"] = "sk-…ice"
	b.helper = &barHelper{Supervisor: b.host.sup}
	b.host.sup = b.helper
	return b
}

func (h *barHelper) requested() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return slices.Clone(h.asked)
}

func (b *barApp) phase(want sglivePhase) {
	b.t.Helper()
	b.pump("the bar", func() bool { return b.sgliveNow().Phase == want })
}

func (b *barApp) press() {
	b.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.SGLive, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
}

// said waits until the last run got line, a number of times in all.
func (b *barApp) said(line string, times int) {
	b.t.Helper()
	for deadline := time.Now().Add(10 * time.Second); ; b.drain(5 * time.Millisecond) {
		got := 0
		for _, said := range b.gateway.Said(b.t) {
			if said == line {
				got++
			}
		}
		if got == times {
			return
		} else if time.Now().After(deadline) {
			b.t.Fatalf("%s came %d times, want %d: %q", line, got, times, b.gateway.Said(b.t))
		}
	}
}

func (b *barApp) noneLeft() {
	b.t.Helper()
	if left := b.gateway.Left(b.t); len(left) > 0 {
		b.t.Errorf("processes %v are left", left)
	}
}

// runs waits for the nth run that got its input.
func (b *barApp) run(n int) sglivetest.Run {
	b.t.Helper()
	for deadline := time.Now().Add(10 * time.Second); len(b.gateway.Runs(b.t)) < n; b.drain(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			b.t.Fatalf("no run %d", n)
		}
	}
	return b.gateway.Runs(b.t)[n-1]
}

// TestSGLiveBarLook: the bar opens in the colours and the font of Settings > Appearance.
func TestSGLiveBarLook(t *testing.T) {
	b := newBarApp(t, "")
	ink := paletteTokensMode("#e0559a", true, false).AccentInk
	for i, test := range []struct{ theme, palette, font, want string }{
		{settings.ThemeLight, settings.DefaultPalette, settings.FontSerif, "--bar-theme light --bar-font serif"},
		{settings.ThemeDark, "#e0559a", settings.FontMono, fmt.Sprintf("--bar-theme dark --bar-font mono --bar-color #%02x%02x%02x", ink.R, ink.G, ink.B)},
		{settings.ThemeBlack, settings.DefaultPalette, settings.FontDefault, "--bar-theme black --bar-font system"},
	} {
		look := &b.prefs.Appearance
		look.Theme, look.Palette, look.Font = test.theme, test.palette, test.font
		b.press()
		if args := strings.Join(b.run(i+1).Args, " "); !strings.HasSuffix(args, test.want) {
			t.Errorf("%s: arguments %s, want %s", test.theme, args, test.want)
		}
		b.phase(sgliveOpen)
		b.closeSGLive()
	}
	b.quit()
	b.noneLeft()
}

// TestSGLiveBarShortcut: the first press opens the bar with the microphone on, the
// next ones turn it off and on, also after a click on the bar's icon.
func TestSGLiveBarShortcut(t *testing.T) {
	b := newBarApp(t, "")
	b.press()
	if b.sgliveNow().Phase != sgliveStarting {
		t.Fatalf("after a press: %+v", b.sgliveNow())
	}
	b.press() // an impatient one
	mic := func(on bool) {
		t.Helper()
		b.pump("the microphone", func() bool { return b.sgliveNow() == sgliveView{Phase: sgliveOpen, Mic: on} })
	}
	mic(true)
	b.press()
	mic(false)
	b.gateway.ClickMic(t, b.run(1))
	mic(true)
	b.press()
	mic(false)
	if runs := b.gateway.Runs(t); len(runs) != 1 {
		t.Fatalf("%d processes", len(runs))
	}
	run := b.gateway.Runs(t)[0]
	if args := strings.Join(run.Args, " "); !strings.Contains(args, "--executor-base-url https://models.example/v1 --executor-model sees-well") || !strings.Contains(run.Input, `"key":"`+barKey+`"`) {
		t.Errorf("arguments %s", args)
	}
	b.closeSGLive()
	if b.sgliveNow() != (sgliveView{}) {
		t.Errorf("closed: %+v", b.sgliveNow())
	}
	b.press() // waits for the old process
	second := b.run(2)
	mic(true)
	if !slices.Equal(b.gateway.Left(t), []int{second.PID}) {
		t.Errorf("%v run", b.gateway.Left(t))
	}
	b.quit()
	b.noneLeft()
	want := []proto.ScreenFollowParams{{PID: run.PID, On: true}, {PID: run.PID}, {PID: second.PID, On: true}, {PID: second.PID}}
	if got := b.helper.followed(); !slices.Equal(got, want) {
		t.Errorf("the helper followed %+v, want %+v", got, want)
	}
}

// TestSGLiveMicStaysOff: only the shortcut and SGLive's page open the microphone,
// not a start by other means, nor the notice after a failure.
func TestSGLiveMicStaysOff(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.press()
	b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
	b.gateway.Crash(t, b.run(1))
	b.phase(sgliveFailed)
	if n := b.notice; n == nil || n.action != actionSGLiveAgain || !strings.Contains(n.text, "ended unexpectedly") || b.sgliveNow().Problem != n.text {
		t.Fatalf("notice %+v, %+v", n, b.sgliveNow())
	}
	b.drain(50 * time.Millisecond)
	if len(b.gateway.Runs(t)) != 1 {
		t.Fatal("it started again by itself")
	}
	b.noticeAction(actionSGLiveAgain)
	b.phase(sgliveOpen)
	b.closeSGLive()
	b.quit()
	if said := b.gateway.Said(t); !slices.Equal(said, []string{`{"mic":true}`}) {
		t.Errorf("said %q", said)
	}
}

// TestSGLiveInTheMenuBar: it opens the bar with the microphone off, and closes it.
func TestSGLiveInTheMenuBar(t *testing.T) {
	b := newBarApp(t, "")
	click := func(label string) {
		t.Helper()
		for _, item := range b.trayItems() {
			if item.Label == label {
				item.Click(item, nil)
				return
			}
		}
		t.Fatalf("no %q in the menu", label)
	}
	click("Open SGLive")
	b.phase(sgliveOpen)
	click("Close SGLive")
	b.phase(sgliveClosed)
	b.quit()
	if said := b.gateway.Said(t); len(said) > 0 {
		t.Errorf("said %q", said)
	}
	b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.On = false })
	for _, item := range b.trayItems() {
		if strings.Contains(item.Label, "SGLive") {
			t.Errorf("%q while SGLive is off", item.Label)
		}
	}
}

// TestSGLiveClosedByItsUser: x is no failure.
func TestSGLiveClosedByItsUser(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.gateway.ClickX(t, b.run(1))
	b.phase(sgliveClosed)
	if b.notice != nil || b.sgliveNow().Problem != "" {
		t.Errorf("notice %+v, %+v", b.notice, b.sgliveNow())
	}
}

// TestSGLiveDoesNotStart: the words for the user and the log have no key, and the
// log no secret address.
func TestSGLiveDoesNotStart(t *testing.T) {
	b := newBarApp(t, sglivetest.ModeExits)
	b.openSGLive(true)
	b.phase(sgliveFailed)
	var line struct{ Token, ASR string }
	if err := json.Unmarshal([]byte(strings.Replace(b.run(1).Input, "asr_base_url", "ASR", 1)), &line); err != nil {
		t.Fatal(err)
	}
	logged := ""
	for _, entry := range b.logs.Tail(1000, "") {
		logged += entry.Message + "\n"
	}
	if !strings.Contains(logged, "bad input") {
		t.Errorf("the log does not say why: %s", logged)
	}
	for _, secret := range []string{barKey, line.Token, strings.Split(line.ASR, "/")[3]} {
		if strings.Contains(logged+b.sgliveNow().Problem, secret) {
			t.Errorf("%s is in the log or the notice", secret)
		}
	}
	b.noneLeft()
}

// TestSGLiveNeeds: without one of these nothing starts, and no key is read.
func TestSGLiveNeeds(t *testing.T) {
	cloud := func(s *settings.Settings) {
		providers.PutSpeech(s, settings.Provider{ID: "openai"})
		s.Features.Transcribe.ASR = "openai"
	}
	for name, tc := range map[string]struct {
		change       func(*settings.Settings)
		text, action string
	}{
		"a model": {func(s *settings.Settings) { s.Features.SGLive.Model = settings.TaskModel{} }, "Choose a model", actionSGLive},
		"the same address": {func(s *settings.Settings) {
			providers.Put(s, settings.Provider{ID: "custom", Endpoint: "https://elsewhere.example/v1", Model: "m"})
		}, "service of SGLive's model changed", actionSGLive},
		"consent":              {func(s *settings.Settings) { s.Features.SGLive.ToldModel.Model = "another" }, "read and allow", actionSGLive},
		"consent for a cloud":  {cloud, "read and allow", actionSGLive},
		"consent for that one": {func(s *settings.Settings) { cloud(s); s.Features.SGLive.ToldRecognizer = "groq" }, "read and allow", actionSGLive},
		"consent for its address": {func(s *settings.Settings) {
			cloud(s)
			s.Features.SGLive.ToldRecognizer, s.Features.SGLive.ToldRecognizerAddress = "openai", "https://elsewhere.example"
		}, "read and allow", actionSGLive},
	} {
		t.Run(name, func(t *testing.T) {
			b := newBarApp(t, "", tc.change)
			b.keyMasks["asr.openai"] = "sk-…"
			b.syncRemote()
			b.press()
			if view := b.sgliveNow(); view.Phase != sgliveClosed || !strings.Contains(view.Problem, tc.text) || b.notice == nil || b.notice.action != tc.action {
				t.Errorf("%+v, notice %+v", view, b.notice)
			}
			if b.bar.gone != nil {
				t.Error("something started")
			}
		})
	}
}

func TestSGLiveNeedsARecognizer(t *testing.T) {
	b := newBarApp(t, "")
	ready := b.local
	b.local = local.NotInstalled{}
	b.press()
	if view := b.sgliveNow(); !strings.Contains(view.Problem, "needs a speech model") || b.notice.action != actionModels || b.bar.gone != nil {
		t.Errorf("%+v", view)
	}
	b.modelsChanged()
	if b.sgliveNow().Problem == "" {
		t.Error("the problem is gone without a speech model")
	}
	b.local = ready
	b.modelsChanged()
	if b.sgliveNow() != (sgliveView{}) {
		t.Errorf("with a speech model: %+v", b.sgliveNow())
	}
}

func TestSGLiveIsOff(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.On = false })
	b.press()
	b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.On = true })
	t.Setenv(sgliveEnv, "ws://127.0.0.1:1/ws")
	b.press() // with the gateway of the variable Voxt starts none
	if b.sgliveNow() != (sgliveView{}) || b.bar.gone != nil {
		t.Errorf("%+v", b.sgliveNow())
	}
}

// waitForPermissions sets how long a start waits for each permission.
func waitForPermissions(t *testing.T, wait time.Duration) {
	t.Helper()
	before, pause := permissionWait, permissionPause
	permissionWait, permissionPause = wait, 10*time.Millisecond
	t.Cleanup(func() { permissionWait, permissionPause = before, pause })
}

// allowed is what the gateway reads of its permissions.
func allowed(accessibility, screen, input bool) string {
	return fmt.Sprintf(`{"accessibility": %t, "screen_recording": %t, "input_monitoring": %t}`, accessibility, screen, input)
}

// TestSGLiveAsksForOnePermission: macOS asks for the next one when the user has
// allowed the one before, nothing asks for one that Voxt has or gets with
// another, and then the bar opens by itself.
func TestSGLiveAsksForOnePermission(t *testing.T) {
	b := newBarApp(t, "")
	waitForPermissions(t, time.Minute)
	b.gateway.Allow(t, allowed(false, false, false))
	b.press()
	waits := func(permission, name string) {
		t.Helper()
		b.pump("the wait for "+name, func() bool { return b.sgliveNow().Missing == permission })
		view := b.sgliveNow()
		if view.Phase != sgliveStarting || !strings.Contains(view.Problem, "“"+name+"”") {
			t.Errorf("%+v", view)
		}
		if n := b.notice; n == nil || n.text != "SGLive needs the permission “"+name+"”." || n.action != actionSGLive {
			t.Errorf("notice %+v", n)
		}
		b.closeNotice()
		if b.press(); b.notice == nil || !strings.Contains(b.notice.text, name) {
			t.Error("the shortcut does not say what it waits for")
		}
	}
	waits(proto.PermissionAccessibility, "Accessibility")
	b.drain(50 * time.Millisecond)
	if got := b.helper.requested(); !slices.Equal(got, []string{proto.PermissionAccessibility}) {
		t.Fatalf("asked for %q at once", got)
	}
	b.gateway.Allow(t, allowed(true, false, true))
	waits(proto.PermissionScreenRecording, "Screen Recording")
	b.gateway.Allow(t, allowed(true, true, true))
	b.pump("permission granted", func() bool { return b.sgliveNow().Missing == "" })
	if b.sgliveNow().Phase != sgliveStarting || b.notice == nil || b.notice.text != "SGLive is starting…" {
		t.Errorf("after granting permission: %+v, notice %+v", b.sgliveNow(), b.notice)
	}
	b.phase(sgliveOpen)
	if b.notice != nil {
		t.Errorf("ready: notice %+v", b.notice)
	}
	b.said(`{"mic":true}`, 1)
	if got := b.helper.requested(); !slices.Equal(got, []string{proto.PermissionAccessibility, proto.PermissionScreenRecording}) {
		t.Errorf("asked for %q", got)
	}
	if b.sgliveNow().Missing != "" || b.sgliveNow().Problem != "" {
		t.Errorf("%+v", b.sgliveNow())
	}
}

func TestSGLivePermissionNotice(t *testing.T) {
	for _, end := range []string{"close", "another notice"} {
		t.Run(end, func(t *testing.T) {
			b := newBarApp(t, "")
			waitForPermissions(t, time.Minute)
			b.gateway.Allow(t, allowed(true, true, false))
			b.press()
			b.pump("Input Monitoring", func() bool { return b.sgliveNow().Missing == proto.PermissionInputMonitoring })
			b.press()
			if end == "close" {
				b.closeSGLive()
				if b.notice != nil {
					t.Errorf("closed: notice %+v", b.notice)
				}
				return
			}
			b.showNotice(sessionNotice{text: "another notice"})
			b.gateway.Allow(t, allowed(true, true, true))
			b.phase(sgliveOpen)
			if b.notice == nil || b.notice.text != "another notice" {
				t.Errorf("ready: notice %+v", b.notice)
			}
		})
	}
}

// TestSGLiveNeedsPermissions: without an answer the start ends and names the one
// that is missing.
func TestSGLiveNeedsPermissions(t *testing.T) {
	b := newBarApp(t, "")
	waitForPermissions(t, 300*time.Millisecond)
	b.gateway.Allow(t, allowed(true, true, false))
	b.openSGLive(true)
	b.pump("the end of the start", func() bool { return b.sgliveNow().Phase == sgliveClosed && b.sgliveNow().Problem != "" })
	if view := b.sgliveNow(); view.Missing != proto.PermissionInputMonitoring || !strings.Contains(view.Problem, "does not have the permission “Input Monitoring”") {
		t.Errorf("%+v", view)
	}
	if n := b.notice; n == nil || n.text != "SGLive needs the permission “Input Monitoring”." {
		t.Errorf("notice %+v", n)
	}
	b.gateway.Allow(t, `{"accessibility": true}`)
	b.openSGLive(true)
	b.phase(sgliveFailed)
	if !strings.Contains(b.sgliveNow().Problem, "could not read which permissions") || len(b.gateway.Runs(t)) > 0 {
		t.Errorf("unreadable: %+v", b.sgliveNow())
	}
}

// blockedKeys is a Keychain that waits for the user.
type blockedKeys struct {
	memKeys
	reading chan struct{}
	answer  chan struct{}
}

func (k *blockedKeys) Get(string) (string, error) {
	close(k.reading)
	<-k.answer
	return "", errors.New("the user said no")
}

// TestSGLiveQuitsWhileTheKeychainAsks: Voxt hung until the user answered.
func TestSGLiveQuitsWhileTheKeychainAsks(t *testing.T) {
	b := newBarApp(t, "")
	keys := &blockedKeys{reading: make(chan struct{}), answer: make(chan struct{})}
	defer close(keys.answer)
	b.keys = keys
	b.openSGLive(true)
	<-keys.reading
	ended := make(chan struct{})
	go func() {
		b.quitSGLive()
		close(ended)
	}()
	select {
	case <-ended:
	case <-time.After(5 * time.Second):
		t.Fatal("it waits for the Keychain")
	}
}

// TestSGLiveMicDoesNotOpen: the next press asks for the microphone again.
func TestSGLiveMicDoesNotOpen(t *testing.T) {
	b := newBarApp(t, sglivetest.ModeDeaf)
	b.press()
	for times := 1; times <= 2; times++ {
		b.said(`{"mic":true}`, times)
		b.pump("the answer", func() bool { return !b.bar.wantMic })
		b.press()
	}
	b.said(`{"mic":true}`, 3)
}

// TestSGLiveEscape: Voxt passes on an Esc that it swallows as its cancel
// shortcut, also one that ends its own recording, but no other shortcut.
func TestSGLiveEscape(t *testing.T) {
	b := newBarApp(t, "")
	b.hotkeyFired(escapeKey) // without a bar
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.startSession(session.StartRequest{Kind: store.KindTranscribe})
	b.pump("the recording", func() bool { return b.sess.State == session.Recording })
	b.hotkeyFired(escapeKey)
	b.said(`{"stop":true}`, 1)
	b.said(`{"hold":false}`, 1)
	b.updateSettings(func(s *settings.Settings) { s.Features.Cancel.Keys = "Control+Option+X" })
	b.hotkeyFired(escapeKey)
	b.press()
	b.said(`{"mic":true}`, 1)
	b.said(`{"stop":true}`, 1)
}

// TestSGLiveLeavesOutTheCleanUpSettings: they are for the text clean-up, and the
// test picture went without them.
func TestSGLiveLeavesOutTheCleanUpSettings(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "custom", Endpoint: "https://models.example/v1", Model: "for-clean-up", Generation: settings.Generation{ExtraBodyJSON: `{"clean": 1}`}})
	})
	b.openSGLive(false)
	b.phase(sgliveOpen)
	if input := b.run(1).Input; strings.Contains(input, "clean") {
		t.Error("the gateway got the settings of the text clean-up")
	}
}

func TestSGLiveNeedsTheSameVoxt(t *testing.T) {
	b := newBarApp(t, "")
	b.host.stale = func() bool { return true }
	b.openSGLive(true)
	b.phase(sgliveClosed)
	if !strings.Contains(b.sgliveNow().Problem, "Voxt was updated") || len(b.gateway.Runs(t)) > 0 {
		t.Errorf("%+v", b.sgliveNow())
	}
}

// TestSGLiveClosesWhileItStarts: closing, quitting and sleep do not wait for it.
func TestSGLiveClosesWhileItStarts(t *testing.T) {
	b := newBarApp(t, sglivetest.ModeSilent)
	b.openSGLive(true)
	b.run(1)
	b.closeSGLive()
	if b.sgliveNow() != (sgliveView{}) {
		t.Errorf("%+v", b.sgliveNow())
	}
	b.quit()
	b.noneLeft()
	if b.notice != nil {
		t.Errorf("notice %+v", b.notice)
	}
}

// TestSGLiveChanges: a bar that runs with something else closes, any other change
// leaves it.
func TestSGLiveChanges(t *testing.T) {
	b := newBarApp(t, "")
	open := func() {
		t.Helper()
		b.drain(50 * time.Millisecond) // the saved settings of the last round
		b.openSGLive(false)
		b.phase(sgliveOpen)
	}
	open()
	b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Shortcut.Keys = "Control+Option+G" })
	b.sgliveChanged()
	if b.sgliveNow().Phase != sgliveOpen {
		t.Fatal("another shortcut closed it")
	}
	for name, change := range map[string]func(){
		"key": func() { b.keyMasks["llm.custom"] = "sk-…two" },
		"consent": func() {
			b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.ToldModel = settings.TaskModel{} })
		},
		"off": func() { b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.On = false }) },
	} {
		b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.On, s.Features.SGLive.ToldModel = true, barModel })
		open()
		change()
		if b.sgliveChanged(); b.sgliveNow().Phase != sgliveClosed {
			t.Errorf("%s: it goes on", name)
		}
	}
	b.quit()
	b.noneLeft()
}

// TestSGLiveSteps: the limit is saved and goes to the next gateway, and a new one
// does not leave the old one running.
func TestSGLiveSteps(t *testing.T) {
	b := newBarApp(t, "")
	for i, want := range []string{"25", "50"} {
		b.openSGLive(false)
		b.phase(sgliveOpen)
		args := b.gateway.Runs(t)[i].Args
		if at := slices.Index(args, "--max-steps"); at < 0 || args[at+1] != want {
			t.Fatalf("run %d: arguments %q, want %s steps", i, args, want)
		}
		if b.setSGLiveSteps(50); b.settings.Get().Features.SGLive.MaxSteps != 50 {
			t.Fatal("the limit is not saved")
		}
		if closed := b.sgliveNow().Phase == sgliveClosed; closed != (i == 0) {
			t.Fatalf("run %d: closed is %t", i, closed)
		}
	}
	b.quit()
	b.noneLeft()
}

// TestSGLiveApproveAll: off until the user turns it on, and a gateway that asks less
// does not outlive the switch.
func TestSGLiveApproveAll(t *testing.T) {
	b := newBarApp(t, "")
	for i, want := range []bool{false, true, false} {
		b.openSGLive(false)
		b.phase(sgliveOpen)
		if args := b.gateway.Runs(t)[i].Args; slices.Contains(args, "--approve-all") != want {
			t.Fatalf("run %d: arguments %q", i, args)
		}
		if state := b.sgliveSettingsModel(); state.ApproveAll != want || strings.Contains(state.Screen.Text, "without asking") != want {
			t.Fatalf("run %d: the settings say %+v", i, state)
		}
		if b.setSGLiveApproveAll(!want); b.settings.Get().Features.SGLive.ApproveAll == want {
			t.Fatal("the switch is not saved")
		}
		if b.sgliveNow().Phase != sgliveClosed {
			t.Fatalf("run %d goes on after the switch", i)
		}
	}
	b.quit()
	b.noneLeft()
}

// TestSGLiveNewHelper: a new helper does not know of the process that runs.
func TestSGLiveNewHelper(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	if err := b.host.sup.Restart(); err != nil {
		t.Fatal(err)
	}
	pid := b.run(1).PID
	b.pump("the new helper to follow", func() bool {
		return slices.Equal(b.helper.followed(), []proto.ScreenFollowParams{{PID: pid, On: true}, {PID: pid, On: true}})
	})
}

// TestSGLiveHeldByADictation: SGLive hears nothing of Voxt's own recordings, and
// its microphone does not open meanwhile. A cancelled one ends the hold too.
func TestSGLiveHeldByADictation(t *testing.T) {
	b := newBarApp(t, "")
	record := func() {
		t.Helper()
		b.startSession(session.StartRequest{Kind: store.KindTranscribe})
		b.pump("the recording", func() bool { return b.sess.State == session.Recording })
	}
	record()
	b.press()
	b.phase(sgliveOpen)
	b.said(`{"hold":true}`, 1)
	if b.press(); b.bar.wantMic {
		t.Error("the microphone opens during a dictation")
	}
	if b.sess.State != session.Recording || b.sess.Kind != store.KindTranscribe || b.sgliveNow().Phase != sgliveOpen {
		t.Errorf("SGLive's shortcut changed the dictation or the bar: %+v, %+v", b.sess, b.sgliveNow())
	}
	b.cancelSession()
	b.said(`{"hold":false}`, 1)
	b.press()
	b.said(`{"mic":true}`, 1)
	record()
	b.said(`{"hold":true}`, 2)
	b.speak()
	b.stopSession()
	b.said(`{"hold":false}`, 2)
	b.said(`{"mic":true}`, 1)
}

// failingAudio is a microphone that fails.
type failingAudio struct{ session.Audio }

func (failingAudio) Record(context.Context, string, proto.CaptureParams, func(session.AudioEvent)) (proto.CaptureResult, error) {
	return proto.CaptureResult{}, errors.New("the helper is gone")
}

func TestSGLiveHoldEndsWithAFailure(t *testing.T) {
	var holds sgliveHolds
	if _, err := (heldAudio{failingAudio{}, &holds}).Record(t.Context(), "1", proto.CaptureParams{}, nil); err == nil || holds.held() {
		t.Errorf("%v, held %t", err, holds.held())
	}
}

// hear sends an utterance as the gateway does.
func (b *barApp) hear(address string) (status int, text string) {
	b.t.Helper()
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	file, err := form.CreateFormFile("file", "utterance.wav")
	if err != nil {
		b.t.Fatal(err)
	}
	voice := make([]byte, asr.BytesPerSecond)
	for i := 0; i < len(voice); i += 2 {
		voice[i+1] = byte(int8(40 * ((i/64)%2*2 - 1)))
	}
	_, _ = file.Write(asr.WAV(voice, asr.SampleRate))
	_ = form.WriteField("prompt", "SGLang, SGLive, vLLM")
	_ = form.Close()
	type answer struct {
		status int
		body   string
	}
	answers := make(chan answer, 1)
	go func() {
		response, err := http.Post(address+"/audio/transcriptions", form.FormDataContentType(), &body)
		if err != nil {
			answers <- answer{body: err.Error()}
			return
		}
		defer response.Body.Close()
		data, _ := io.ReadAll(response.Body)
		answers <- answer{response.StatusCode, strings.TrimSpace(string(data))}
	}()
	var got answer
	b.pump("the words", func() bool {
		select {
		case got = <-answers:
			return true
		default:
			b.post(func() {}) // pump looks again after a post
			return false
		}
	})
	return got.status, got.body
}

// TestSGLiveHears: the words come from the recognizer of dictation, with the
// dictionary and beside a dictation, and nothing goes into the history.
func TestSGLiveHears(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Dictionary.Enabled = true })
	if err := b.lib.store.Dictionary().Put(t.Context(), store.Term{ID: "1", Term: "VoxtNotes", Aliases: []string{"Notes"}, Enabled: true}); err != nil {
		t.Fatal(err)
	}
	b.openSGLive(false)
	b.phase(sgliveOpen)
	var line struct {
		ASR string `json:"asr_base_url"`
	}
	if err := json.Unmarshal([]byte(b.run(1).Input), &line); err != nil {
		t.Fatal(err)
	}
	if status, text := b.hear(line.ASR); status != 200 || text != `{"text":"open VoxtNotes"}` {
		t.Fatalf("answered %d %s", status, text)
	}
	if len(b.history()) > 0 || b.sess.State != session.Idle {
		t.Errorf("history %+v", b.history())
	}

	// From now on a service in the cloud would hear it, which nobody allowed.
	b.updateSettings(func(s *settings.Settings) {
		providers.PutSpeech(s, settings.Provider{ID: "openai"})
		s.Features.Transcribe.ASR = "openai"
	})
	b.keyMasks["asr.openai"] = "sk-…"
	b.syncRemote()
	if status, text := b.hear(line.ASR); status == 200 || b.sgliveNow().Phase != sgliveClosed {
		t.Errorf("without consent: %d %s, %+v", status, text, b.sgliveNow())
	}
	if calls, _ := b.heard.uploads(); calls != 1 {
		t.Errorf("%d recognitions", calls)
	}
}
