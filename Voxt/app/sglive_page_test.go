package main

import (
	"slices"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func sgliveInSidebar(a *app) (group, badge string) {
	for _, group := range a.navModel().Groups {
		for _, page := range group.Pages {
			if page.Path == sglivePath {
				return group.Title, page.Badge
			}
		}
	}
	return "", ""
}

// TestSGLivePageShows: the page is in the sidebar, the rail and the palette only if
// this Voxt contains SGLive and it is on, in the sidebar with the other features. Turning it off leaves the page.
func TestSGLivePageShows(t *testing.T) {
	a, tt, _, fake := newSGLiveApp(t)
	a.navigate("/home")
	check := func(want bool) {
		t.Helper()
		frames(tt)
		listed := slices.ContainsFunc(a.commandList(), func(c command) bool { return c.id == "go"+sglivePath })
		group, _ := sgliveInSidebar(a)
		if want && group != "Features" || !want && group != "" || listed != want {
			t.Fatalf("in the sidebar's group %q, in the palette %t, want %t", group, listed, want)
		}
	}
	check(true)
	a.navigate("/home")
	click(t, tt, "SGLive")
	if a.shownPath() != sglivePath {
		t.Fatalf("the sidebar went to %s", a.shownPath())
	}
	a.setRail(true)
	a.navigate("/home")
	frames(tt)
	clickControl(t, tt, "SGLive")
	if a.shownPath() != sglivePath {
		t.Fatalf("the rail went to %s", a.shownPath())
	}
	fake.view = sgliveView{Phase: sgliveOpen}
	if _, badge := sgliveInSidebar(a); badge != "Open" {
		t.Fatalf("badge %q while it is open", badge)
	}
	fake.view = sgliveView{}
	if _, badge := sgliveInSidebar(a); badge != "" {
		t.Fatalf("badge %q while it is closed", badge)
	}

	a.navigate(sgliveSetupPath)
	a.setSGLiveOn(false)
	if a.router.Path() != "/home" || a.shownPath() != sgliveSetupPath {
		t.Fatalf("turned off: %s under %s", a.router.Path(), a.shownPath())
	}
	a.navigate("/home")
	check(false)
	if a.navigate(sglivePath); a.shownPath() != "/home" {
		t.Fatalf("the hidden page opens %s", a.shownPath())
	}

	a.setSGLiveOn(true)
	check(true)
	sgliveShipped = func() bool { return false }
	a.settingsRevision++ // a Voxt never loses SGLive while it runs
	check(false)
}

// TestSGLivePageHistory: going back does not show the page of an SGLive that is off.
func TestSGLivePageHistory(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	a.navigate(sglivePath)
	a.navigate("/history")
	a.setSGLiveOn(false)
	a.router.Back()
	frames(tt)
	if a.router.Path() != "/home" || a.nav != "/home" {
		t.Fatalf("back to %s, the sidebar at %s", a.router.Path(), a.nav)
	}
}

// TestSGLivePageOpens: one click opens the real bar with the microphone on, also after
// a failure and after a wait for a permission. The same button closes it, and the
// second click of a double click does nothing.
func TestSGLivePageOpens(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	waitForPermissions(t, time.Minute)
	tt := ui.NewTester(b.view, windowWidth, 900)
	b.navigate(sglivePath)
	open := func() {
		t.Helper()
		frames(tt)
		tt.Advance(sglivePressSettles)
		clickControl(t, tt, "Open SGLive")
		if b.sgliveNow().Phase != sgliveStarting || !has(tt, "Starting…") {
			t.Fatalf("after one click: %+v, %q", b.sgliveNow(), tt.Texts())
		}
		tt.Advance(150 * time.Millisecond)
		if clickControl(t, tt, "Close SGLive"); b.sgliveNow().Phase == sgliveClosed {
			t.Fatal("the second click closed it")
		}
	}
	listens := func() {
		t.Helper()
		b.pump("the microphone", func() bool { return b.sgliveNow() == sgliveView{Phase: sgliveOpen, Mic: true} })
		if frames(tt); !has(tt, "Open. The microphone is on.") {
			t.Fatalf("open: %q", tt.Texts())
		}
	}
	open()
	listens()
	b.gateway.Crash(t, b.run(1))
	b.phase(sgliveFailed)
	open()
	listens()
	tt.Advance(sglivePressSettles)
	clickControl(t, tt, "Close SGLive")
	if b.sgliveNow() != (sgliveView{}) || !has(tt, "SGLive is closed.") {
		t.Fatalf("closed: %+v, %q", b.sgliveNow(), tt.Texts())
	}
	tt.Advance(150 * time.Millisecond)
	if clickControl(t, tt, "Open SGLive"); b.sgliveNow() != (sgliveView{}) {
		t.Fatalf("the second click opened it again: %+v", b.sgliveNow())
	}

	b.gateway.Allow(t, allowed(false, true, true))
	open()
	b.pump("the wait", func() bool { return b.sgliveNow().Missing == proto.PermissionAccessibility })
	if frames(tt); !has(tt, "Open System Settings") {
		t.Fatalf("waiting: %q", tt.Texts())
	}
	settings, _ := tt.Find(platformText("Open System Settings"))
	if shut, ok := tt.Find("Close SGLive"); !ok || settings.Y != shut.Y || settings.X < shut.X {
		t.Fatalf("System Settings is not the main button: %v beside %v", settings, shut)
	}
	b.gateway.Allow(t, allowed(true, true, true))
	listens()
	b.quit()
	b.noneLeft()
}

// TestSGLivePageSetup: what is missing is said on the page, and its one button leads
// to where it is solved.
func TestSGLivePageSetup(t *testing.T) {
	a, tt, _, fake := newSGLiveApp(t)
	leads := func(problem, button, path string) {
		t.Helper()
		a.navigate(sglivePath)
		frames(tt)
		if !has(tt, problem) || has(tt, "Open SGLive") {
			t.Fatalf("no %q, or it can open: %q", problem, tt.Texts())
		}
		clickControl(t, tt, button)
		if a.shownPath() != path || len(fake.opened) != 0 {
			t.Fatalf("%s went to %s, opened %v", button, a.shownPath(), fake.opened)
		}
	}
	leads("Choose a model for SGLive in its settings.", "SGLive settings", sgliveSetupPath)
	a.setSGLiveModel("openai gpt-4.1")
	fake.ready = false
	leads("SGLive needs a speech model to hear you.", "Open Models", modelsPath)
	fake.ready = true
	leads("read and allow what it sends", "SGLive settings", sgliveSetupPath)
	a.allowSGLiveScreen()
	a.navigate(sglivePath)
	frames(tt)
	clickControl(t, tt, "Open SGLive")
	if !slices.Equal(fake.opened, []bool{true}) {
		t.Fatalf("opened with the microphone %v", fake.opened)
	}
}

// TestSGLivePageAfterAFailure: a bar that closed because its service refused the key
// can start again, and the way to the key is on the page.
func TestSGLivePageAfterAFailure(t *testing.T) {
	b := newBarApp(t, "")
	tt := ui.NewTester(b.view, windowWidth, 900)
	b.sgliveStopped(&sgliveTrouble{text: "The key was refused.", action: actionLanguage, failed: true})
	b.navigate(sglivePath)
	frames(tt)
	if !has(tt, "SGLive stopped.") || !has(tt, "The key was refused.") || !has(tt, "Open SGLive") {
		t.Fatalf("%q", tt.Texts())
	}
	clickControl(t, tt, "Open Models")
	if b.shownPath() != remotePath {
		t.Fatalf("went to %s", b.shownPath())
	}
	b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Shortcut = settings.Hotkey{} })
	b.navigate(sglivePath)
	frames(tt)
	clickControl(t, tt, "SGLive Not set")
	if b.keyRec.ID == "" {
		t.Fatal("the shortcut cannot be set on the page")
	}
}

func TestSGLivePageDemoActionControls(t *testing.T) {
	for _, test := range []struct{ fixture, button, want string }{
		{"closed", "Open SGLive", "openSGLiveToSpeak"},
		{"starting", "Close SGLive", "closeSGLive"},
		{"waiting", "Open System Settings", "openPrivacy " + privacyAccessibility},
		{"waiting", "Close SGLive", "closeSGLive"},
		{"open", "Close SGLive", "closeSGLive"},
		{"listening", "Close SGLive", "closeSGLive"},
		{"failed", "Open SGLive", "openSGLiveToSpeak"},
		{"cannot-work", "Open Models", "noticeAction " + actionLanguage},
		{"cannot-work", "Open SGLive", "openSGLiveToSpeak"},
		{"permission", "Open System Settings", "openPrivacy " + privacyScreenCapture},
		{"permission", "Open SGLive", "openSGLiveToSpeak"},
		{"no-model", "SGLive settings", "noticeAction " + actionSGLive},
		{"no-speech-model", "Open Models", "noticeAction " + actionModels},
		{"no-consent", "SGLive settings", "noticeAction " + actionSGLive},
		{"closed", "SGLive settings", "navigate " + sgliveSetupPath},
		{"closed", "SGLive ⌃⌥S", "recordKeys sglive/0"},
	} {
		host, err := loadMeetingDemoHost("testdata/meeting")
		if err != nil {
			t.Fatal(err)
		}
		selectMeetingDemoFixture(t, host, "en/sglive-page-"+test.fixture)
		tester := newMeetingDemoTester(t, host)
		if err := tester.ClickControl(platformText(test.button)); err != nil {
			t.Fatalf("%s: %v (controls %q)", test.fixture, err, tester.AccessLabels())
		}
		frames(tester)
		if !slices.Equal(host.calls, []string{test.want}) {
			t.Errorf("%s, %s: %q, want %q", test.fixture, test.button, host.calls, test.want)
		}
	}
}
