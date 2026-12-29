package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// homeTester is the test app on Home, in a window tall enough to show all
// of it.
func homeTester(t *testing.T) (*app, *ui.Tester) {
	t.Helper()
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	a.navigate("/home")
	frames(tt)
	return a, tt
}

// hasSuffix reports whether a text on screen ends with s.
func hasSuffix(tt *ui.Tester, s string) bool {
	frames(tt)
	for _, x := range tt.Texts() {
		if strings.HasSuffix(x, s) {
			return true
		}
	}
	return false
}

// allowAll makes the Microphone and Accessibility allowed, as the helper
// would say.
func allowAll(a *app) {
	a.perms.mic, a.perms.access, a.perms.checked = permission.Granted, true, true
	a.hotkeys.Installed = true
}

func TestHomeReadiness(t *testing.T) {
	a, tt := homeTester(t)
	for _, s := range []string{
		"No speech model yet", "No LLM service yet", "2 steps to go",
		platformText("Without Accessibility access, results are copied for you to paste, and shortcuts such as Right ⌥ do not work."),
	} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, tt.Texts())
		}
	}
	// The Accessibility step already says the shortcut waits for it; once
	// allowed, a shortcut whose tap is not in yet says so itself.
	if has(tt, "Right ⌥ (once Accessibility is allowed)") {
		t.Errorf("the shortcut repeats the Accessibility step: %q", tt.Texts())
	}
	a.perms.access = true
	if !has(tt, "Right ⌥ (once Accessibility is allowed)") {
		t.Errorf("no shortcut waiting for its tap: %q", tt.Texts())
	}
	a.perms.access = false
	// The Models card has the way to each: speech models are local,
	// LLM services are set up on their page.
	if _, ok := tt.Find("Hears your voice: Download (" + a.obDownloadLeft() + ")"); !ok {
		t.Fatalf("no download on the speech line: %q", tt.Texts())
	}
	clickControl(t, tt, "Polishes, translates and writes: Set up…")
	if a.shownPath() != remotePath || !a.provDlg.open || a.provDlg.id != "custom" {
		t.Fatalf("Home LLM setup opened %q on %s, dialog %v", a.provDlg.id, a.shownPath(), a.provDlg.open)
	}
	a.provDlg = providerDialog{}
	frames(tt)
	a.navigate("/home")

	// A speech model only: the language model is missing.
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
	if !has(tt, "No LLM service yet") || !has(tt, fakeASRModel.Name) {
		t.Errorf("no language model: %q", tt.Texts())
	}

	// All ready: no list at all; the models show in their own card.
	readyModels(a)
	allowAll(a)
	for _, s := range []string{"Speech recognition", "Microphone"} {
		if hasExact(tt, s) {
			t.Errorf("ready, still %q: %q", s, tt.Texts())
		}
	}
	if hasSuffix(tt, " to go") {
		t.Errorf("ready, still the list: %q", tt.Texts())
	}

	// A shortcut the system takes says so, and opens Transcribe.
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Command+Space", Trigger: settings.TriggerTap}}
	})
	clash := "Transcribe's shortcut " + uitext.HotkeyText("Command+Space") + ": " + i18n.Platform("macOS uses these keys for Spotlight.", "Windows uses these keys for switching the input language.")
	if !has(tt, "1 step to go") || !has(tt, clash) {
		t.Errorf("no clash: %q", tt.Texts())
	}
	// What is ready shows again, quieter, under what is missing.
	if !hasExact(tt, fakeLLMModel.Name) {
		t.Errorf("not ready, no ready line: %q", tt.Texts())
	}
	click(t, tt, "Shortcut: Open Transcribe")
	if a.shownPath() != "/settings/transcribe" {
		t.Errorf("went to %s", a.shownPath())
	}
}

// TestHomeReadinessLive: the list comes and goes as things stop or
// start being ready, while Home shows.
func TestHomeReadinessLive(t *testing.T) {
	a, tt := homeTester(t)
	readyModels(a)
	allowAll(a)
	if hasSuffix(tt, " to go") {
		t.Fatalf("ready, a list: %q", tt.Texts())
	}
	// Accessibility taken away.
	a.perms.access = false
	if !has(tt, "1 step to go") || !has(tt, platformText("Without Accessibility access, results are copied for you to paste, and shortcuts such as Right ⌥ do not work.")) {
		t.Errorf("access revoked: %q", tt.Texts())
	}
	a.perms.access = true
	if hasSuffix(tt, " to go") {
		t.Errorf("access back, still a list: %q", tt.Texts())
	}
	// The language model removed.
	a.local.(*fakeLocal).Chat = nil
	if !has(tt, "No LLM service yet") {
		t.Errorf("model deleted: %q", tt.Texts())
	}
	readyModels(a)
	if hasSuffix(tt, " to go") {
		t.Errorf("model back, still a list: %q", tt.Texts())
	}
	// The Microphone denied; the helper failed.
	a.perms.mic = permission.Denied
	a.host.sup.(*fakeSupervisor).set(helper.Status{State: helper.Failed, Reason: helper.FailCrashed, Err: "exit status 2"})
	if !has(tt, "2 steps to go") {
		t.Errorf("mic denied, helper failed: %q", tt.Texts())
	}
	// A helper that is starting is not a step.
	a.host.sup.(*fakeSupervisor).set(helper.Status{State: helper.Starting})
	if !has(tt, "1 step to go") {
		t.Errorf("helper starting: %q", tt.Texts())
	}
}

func TestSloganHint(t *testing.T) {
	join := func(h *settings.Hotkey) string {
		b, k, a := sloganHintFor(i18n.CurrentTranslator(), h)
		return b + "[" + k + "]" + a
	}
	for _, tc := range []struct {
		h      *settings.Hotkey
		en, zh string
	}{
		{&settings.Hotkey{Keys: "Fn", Trigger: settings.TriggerTap}, "Press [fn] to start", "按 [fn] 开始"},
		{&settings.Hotkey{Keys: "Fn"}, "Press [fn] to start", "按 [fn] 开始"},
		{&settings.Hotkey{Keys: "RightCommand", Trigger: settings.TriggerDouble}, "Double-press [Right ⌘] to start", "双击 [右 ⌘] 开始"},
		{&settings.Hotkey{Keys: "Option+Space", Trigger: settings.TriggerLong}, "Hold [⌥Space] and speak", "按住 [⌥空格] 说话"},
		{nil, "Add a shortcut to start[]", "先设置一个快捷键[]"},
	} {
		i18n.SetLocale("en")
		if got := join(tc.h); got != platformText(tc.en) {
			t.Errorf("en %+v: %q, want %q", tc.h, got, platformText(tc.en))
		}
		i18n.SetLocale("zh-Hans")
		if got := join(tc.h); got != platformText(tc.zh) {
			t.Errorf("zh %+v: %q, want %q", tc.h, got, platformText(tc.zh))
		}
	}
	i18n.SetLocale("en")
}

// TestHomeSlogan: the slogan shows Transcribe's first shortcut in a key
// cap, and without one, a link to add it.
func TestHomeSlogan(t *testing.T) {
	a, tt := homeTester(t)
	for _, s := range []string{"Speak anywhere and Voxt types at your cursor", "Press", "Right ⌥", "to start"} {
		if !hasExact(tt, s) {
			t.Errorf("no %q in %q", s, tt.Texts())
		}
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Option+Space", Trigger: settings.TriggerLong}, {Keys: "Fn"}}
	})
	if !hasExact(tt, "Hold") || !hasExact(tt, "⌥Space") || !hasExact(tt, "and speak") {
		t.Errorf("long: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Hotkeys = nil })
	if !hasExact(tt, "Add a shortcut to start") {
		t.Errorf("no shortcut: %q", tt.Texts())
	}
	click(t, tt, "Add a shortcut to start")
	if a.shownPath() != "/settings/shortcuts" {
		t.Errorf("went to %s", a.shownPath())
	}
}

func TestHomeHistoryReadError(t *testing.T) {
	a, tt := homeTester(t)
	a.hm.err = "fixture read failed"
	a.hm.gen++
	frames(tt)
	if !hasExact(tt, "Could not read the history.") {
		t.Fatalf("the history read error is missing: %q", tt.Texts())
	}
}

// TestReadHomeUsage: only results with text count, up to homeNewResults, and the features among them are used.
func TestReadHomeUsage(t *testing.T) {
	a, _, _ := newTestApp(t)
	h, now := a.lib.store.History(), time.Now()
	put := func(id string, kind store.Kind, status store.Status, result string) {
		t.Helper()
		if err := h.Put(context.Background(), store.Entry{ID: id, Kind: kind, CreatedAt: now, Status: status, Result: result, ASRMS: 320}); err != nil {
			t.Fatal(err)
		}
	}
	put("failed", store.KindRewrite, store.StatusFailed, "")
	put("blank", store.KindRewrite, store.StatusDone, "  ")
	put("spoken", store.KindTranscribe, store.StatusDone, "Hello.")
	put("translated", store.KindTranslate, store.StatusDone, "Bonjour.")
	usage, err := readHomeUsage(context.Background(), h, now)
	if err != nil || usage.count != 2 || usage.asrCount != 2 || usage.asrMS != 640 || !usage.used["transcribe"] || !usage.used["translate"] || usage.used["rewrite"] {
		t.Fatalf("usage %+v, %v", usage, err)
	}
	for index := range homeNewResults {
		put(fmt.Sprintf("more-%d", index), store.KindTranscribe, store.StatusDone, "More.")
	}
	if usage, err = readHomeUsage(context.Background(), h, now); err != nil || usage.count < homeNewResults {
		t.Fatalf("a user with many results counts %d, %v", usage.count, err)
	}
	if groupDigits(1234567) != "1,234,567" || groupDigits(999) != "999" {
		t.Errorf("groupDigits %s %s", groupDigits(1234567), groupDigits(999))
	}
}

// TestHomeSteps: a new user sees the first steps, with those done ticked; later Home suggests one untried feature until it is hidden.
func TestHomeSteps(t *testing.T) {
	translator := i18n.NewTranslator("en")
	input := homeFixtureInput()
	readiness := homeFixtureReadiness()
	input.Readiness = buildHomeReadinessList(translator, input.Features, readiness)
	input.Usage = homeUsage{count: 3, used: map[string]bool{"translate": true}}
	state := buildHomeViewState(translator, input)
	if len(state.Steps) != 5 || state.StepsDone != "2 of 5 done" || !state.Steps[0].Done || !state.Steps[1].Done || state.Next != nil {
		t.Fatalf("a new user sees %+v (%s), next %+v", state.Steps, state.StepsDone, state.Next)
	}
	input.Features.Hidden = []string{settings.HideTranslate, "meetings"} // Translate can no longer be hidden
	if state = buildHomeViewState(translator, input); len(state.Steps) != 4 {
		t.Errorf("with features hidden: %+v", state.Steps)
	}
	input.Features.Hidden = nil
	input.Usage.count = homeNewResults
	state = buildHomeViewState(translator, input)
	if state.Steps != nil || state.Next == nil || state.Next.ID != "meetings" {
		t.Fatalf("a regular user sees steps %+v, next %+v", state.Steps, state.Next)
	}
	input.Hidden, input.Usage.used["notes"] = []string{"meetings"}, true
	if state = buildHomeViewState(translator, input); state.Next == nil || state.Next.ID != "snippets" {
		t.Errorf("with meetings hidden and notes used, next is %+v", state.Next)
	}
	input.KeepHistory = false
	if state = buildHomeViewState(translator, input); state.Steps != nil || state.Next != nil {
		t.Errorf("without a history Home cannot know what was tried: %+v %+v", state.Steps, state.Next)
	}
}

// selfFront is Voxt as the app in front.
func selfFront() *proto.App {
	return &proto.App{PID: os.Getpid(), BundleID: "dev.hehehai.voxtnew", Name: "Voxt"}
}

func TestTryPlace(t *testing.T) {
	a, _, tt := newTestApp(t)
	other := proto.App{PID: 77, BundleID: "com.apple.Notes"}
	cases := []struct {
		path   string
		target proto.App
		kind   store.Kind
		want   tryPlace
	}{
		{"/home", *selfFront(), store.KindTranscribe, placeNone},
		{"/home", *selfFront(), store.KindRewrite, placeNone},
		{"/home", other, store.KindTranscribe, placeNone},
		{"/settings/translate", *selfFront(), store.KindTranslate, placeNone},
		{"/settings/translate", *selfFront(), store.KindTranscribe, placeNone},
		{"/dictionary", *selfFront(), store.KindTranscribe, placeNone},
	}
	for _, tc := range cases {
		a.navigate(tc.path)
		if got := a.tryPlace(tc.kind, tc.target); got != tc.want {
			t.Errorf("%s %s in %s: %v, want %v", tc.path, tc.kind, tc.target.BundleID, got, tc.want)
		}
	}
	a.navigate("/settings/general")
	if a.tryPlace(store.KindTranscribe, *selfFront()) != placeNone {
		t.Error("a try under the settings")
	}
	a.openOnboarding()
	a.ob.step = obTranslate
	if a.tryPlace(store.KindTranslate, *selfFront()) != placeOnboarding || a.tryPlace(store.KindTranscribe, *selfFront()) != placeIgnore {
		t.Error("the guide's places")
	}
	a.ob.step = obModels
	if a.tryPlace(store.KindTranscribe, *selfFront()) != placeIgnore {
		t.Error("a shortcut on a step without a try")
	}
	_ = tt
}

// TestHomeShortcutStartsNormalSession (#4199): Home has no Try area, so a
// shortcut there always starts a normal, visible, persisted session.
func TestHomeShortcutStartsNormalSession(t *testing.T) {
	for _, tried := range []bool{false, true} {
		t.Run(map[bool]string{false: "first use", true: "returning"}[tried], func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello aura link", &fakeChat{text: "Hello, Voxt."})
			self := func(afterMS int) string {
				b, _ := json.Marshal(helpertest.Script{AfterMS: afterMS, Method: proto.MethodHotkeyEvent,
					Params: mustJSON(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, T: 1, Front: selfFront()})})
				return string(b)
			}
			a := newSessionApp(t, script(t, self(500), self(400)), func(s *settings.Settings) {
				set(s)
				s.Setup.Tried = tried
			}, keys)
			a.navigate("/home")
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if a.sess.Try || a.sess.State != session.Done || a.sess.Result != "Hello, Voxt." {
				t.Fatalf("end %+v", a.sess)
			}
			shown := a.sess.Inserted || a.answer.open
			if !shown {
				t.Errorf("result shown nowhere: inserted %v, card %v, notice %+v", a.sess.Inserted, a.answer.open, a.notice)
			}
			if es := a.history(); len(es) != 1 || es[0].Result != "Hello, Voxt." {
				t.Errorf("history %+v", es)
			}
		})
	}
}

// TestShortcutInOwnField (FB10): the shortcut pressed while a field of
// the window has the focus starts a session, with the overlay, that types
// into the field as in another app, and one with no field focused shows as well.
func TestShortcutInOwnField(t *testing.T) {
	a, tt := pageTester(t, "/settings/transcribe")
	readyModels(a)
	drain := queuePosts(a)
	openInstructions(t, a, tt)
	if got := a.tryPlace(store.KindTranscribe, *selfFront()); got != placeNone {
		t.Fatalf("rules field focused: %v, want no try", got)
	}
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: selfFront()})
	drain()
	frames(tt)
	if a.sess.ID == "" || a.sess.Try || !a.ov.shown {
		t.Fatalf("not a session with the overlay: %+v, overlay %v", a.sess, a.ov.shown)
	}
	a.cancelSession()
	drain()
	frames(tt)
	// Nothing focused: still a session with the overlay, as the page shows no try.
	a.navigate("/settings/transcribe")
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: selfFront()})
	drain()
	frames(tt)
	if a.sess.ID == "" || a.sess.Try || !a.ov.shown {
		t.Errorf("on the feature's section: %+v, overlay %v", a.sess, a.ov.shown)
	}
}

// homeShots saves Home with its usage populated, at the top and scrolled
// to its end.
func homeShots(a *app, tt *ui.Tester, save func(string)) {
	a.host.sup.Start(context.Background())
	readyModels(a)
	allowAll(a)
	a.clearNotices()
	a.navigate("/home")
	a.historyChanged()
	frames(tt)
	save("page-home-ready")
	w, h := snapshotSize()
	for range 5 {
		tt.Scroll(float32(w)-100, float32(h)/2, 0, 2000)
		frames(tt)
	}
	save("page-home-ready-end")
	a.sessionChanged(session.Snapshot{Rev: a.sess.Rev + 1})
}

// TestWidePageCentered: in a window much wider than a page's column (full
// screen), the column sits in the middle of the page.
func TestWidePageCentered(t *testing.T) {
	a, _, tt := newTestApp(t)
	const w = 1700
	tt.SetSize(w, 1100)
	if err := a.lib.store.History().Put(context.Background(), store.Entry{
		ID: "wide", Kind: store.KindTranscribe, CreatedAt: time.Now(), Status: store.StatusDone,
		Result: "wide", ASRModel: "fixture-speech-model",
	}); err != nil {
		t.Fatal(err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false }) // the hint line shows without Recent
	a.navigate("/home")
	a.historyChanged()
	frames(tt)
	title, ok1 := tt.Find("Models")
	manage, ok2 := tt.Find("Manage")
	if !ok1 || !ok2 {
		t.Fatalf("found Models %v, Manage %v", ok1, ok2)
	}
	left := title.X - sidebarWidth
	right := w - (manage.X + manage.W)
	if math.Abs(float64(left-right)) > 20 || left < 300 {
		t.Errorf("the column: %.0f from the sidebar, %.0f from the window's edge", left, right)
	}
	// Dictionary is one column too.
	putWord(t, a)
	a.navigate("/dictionary")
	frames(tt)
	name, ok1 := tt.Find("Learn from my fixes")
	if !ok1 {
		t.Fatal("no row on Dictionary")
	}
	if d := name.X - title.X; math.Abs(float64(d)) > 40 {
		t.Errorf("Dictionary's column starts %.0f from Home's", d)
	}
}
