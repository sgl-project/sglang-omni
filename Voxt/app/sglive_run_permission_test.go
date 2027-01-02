package main

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// waitForPermissions sets how long a start waits for each permission.
func waitForPermissions(t *testing.T, wait time.Duration) {
	t.Helper()
	before, pause := permissionWait, permissionPause
	permissionWait, permissionPause = wait, 10*time.Millisecond
	t.Cleanup(func() { permissionWait, permissionPause = before, pause })
}

// needs sets which permissions a start asks for, instead of those of this system.
func needs(t *testing.T, permissions ...string) {
	before := sglivePermissions
	sglivePermissions = permissions
	t.Cleanup(func() { sglivePermissions = before })
}

func needsAllOfMacOS(t *testing.T) {
	needs(t, proto.PermissionMicrophone, proto.PermissionAccessibility, proto.PermissionScreenRecording, proto.PermissionInputMonitoring)
}

// TestSGLiveNeedsOnlyTheMicrophone: a start on Windows does not read what only macOS has.
func TestSGLiveNeedsOnlyTheMicrophone(t *testing.T) {
	onlyMicrophone := []string{proto.PermissionMicrophone}
	if runtime.GOOS != "windows" {
		needs(t, onlyMicrophone...)
	} else if !slices.Equal(sglivePermissions, onlyMicrophone) {
		t.Fatalf("a start on Windows needs %q", sglivePermissions)
	}
	b := newBarApp(t, "")
	b.gateway.Allow(t, "--permissions requires macOS")
	b.press()
	b.phase(sgliveOpen)
	if asked := b.helper.requested(); len(asked) > 0 {
		t.Errorf("asked for %q", asked)
	}
	b.quit()
	b.noneLeft()
}

// allowed is what the gateway reads of its permissions.
func allowed(accessibility, screen, input bool) string {
	return fmt.Sprintf(`{"accessibility": %t, "screen_recording": %t, "input_monitoring": %t}`, accessibility, screen, input)
}

// TestSGLiveAsksForOnePermission: macOS asks for the next one when the user has
// allowed the one before, nothing asks for one that Voxt has or gets with
// another, and then the bar opens by itself.
func TestSGLiveAsksForOnePermission(t *testing.T) {
	needsAllOfMacOS(t)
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
		if n := b.cachedNotice(); n == nil || n.Text != "SGLive needs the permission “"+name+"”." || n.Action != actionSGLive {
			t.Errorf("notice %+v", n)
		}
		b.closeNotice()
		b.press()
		if n := b.cachedNotice(); n == nil || !strings.Contains(n.Text, name) {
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
	if n := b.cachedNotice(); b.sgliveNow().Phase != sgliveStarting || n == nil || n.Text != "SGLive is starting…" {
		t.Errorf("after granting permission: %+v, notice %+v", b.sgliveNow(), n)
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

func (b *barApp) checkMissingLanguage(want string) {
	b.t.Helper()
	previous := i18n.Locale()
	b.t.Cleanup(func() { i18n.SetLocale(previous) })
	seq := b.noticeSeq
	b.setAppLanguage("zh-Hans")
	b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive 需要“输入监控”权限" || n.Action != actionSGLive || b.noticeSeq != seq {
		b.t.Errorf("missing permission notice: %+v", n)
	}
	if page, settings := b.sglivePageModel(), b.sgliveSettingsModel(); !strings.Contains(page.Problem, want) || page.Problem != settings.Problem {
		b.t.Errorf("missing permission on the page %q, in settings %q", page.Problem, settings.Problem)
	}
}

// TestSGLiveLosesAPermission: if macOS takes a permission away while the bar is open,
// Voxt names it, waits for it and opens the bar again, with the microphone off.
func TestSGLiveLosesAPermission(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	waitForPermissions(t, time.Minute)
	b.press()
	b.phase(sgliveOpen)
	b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
	b.gateway.Allow(t, allowed(true, false, true))
	b.gateway.LosePermission(t, b.gateway.Runs(t)[0])
	b.pump("the wait for Screen Recording", func() bool { return b.sgliveNow().Missing == proto.PermissionScreenRecording })
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive needs the permission “Screen Recording”." || n.Action != actionSGLive {
		t.Errorf("notice %+v", n)
	}
	b.gateway.Allow(t, allowed(true, true, true))
	b.phase(sgliveOpen)
	b.drain(50 * time.Millisecond)
	if runs := b.gateway.Runs(t); len(runs) != 2 || b.sgliveNow().Mic {
		t.Errorf("%d runs, microphone on: %t", len(runs), b.sgliveNow().Mic)
	}
	b.quit()
	b.noneLeft()
}

// TestSGLiveLatePermissionEvent: the news of a lost permission can arrive after the bar failed or closed, and then nothing starts.
func TestSGLiveLatePermissionEvent(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	b.press()
	b.phase(sgliveOpen)
	b.gateway.Crash(t, b.gateway.Runs(t)[0])
	b.phase(sgliveFailed)
	b.sgliveLostPermission(b.bar.start)
	b.drain(50 * time.Millisecond)
	if runs := b.gateway.Runs(t); len(runs) != 1 || b.sgliveNow().Phase != sgliveFailed {
		t.Errorf("%d runs, phase %v", len(runs), b.sgliveNow().Phase)
	}
	b.quit()
	b.noneLeft()
}

func TestSGLivePermissionNotice(t *testing.T) {
	needsAllOfMacOS(t)
	for _, end := range []string{"close", "another notice"} {
		t.Run(end, func(t *testing.T) {
			b := newBarApp(t, "")
			waitForPermissions(t, time.Minute)
			b.gateway.Allow(t, allowed(true, true, false))
			b.press()
			b.pump("Input Monitoring", func() bool { return b.sgliveNow().Missing == proto.PermissionInputMonitoring })
			b.press()
			if end == "close" {
				b.checkMissingLanguage("SGLive 需要“输入监控”权限")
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
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	waitForPermissions(t, 300*time.Millisecond)
	b.gateway.Allow(t, allowed(true, true, false))
	b.openSGLive(true)
	b.pump("the end of the start", func() bool { return b.sgliveNow().Phase == sgliveClosed && b.sgliveNow().Problem != "" })
	if view := b.sgliveNow(); view.Missing != proto.PermissionInputMonitoring || !strings.Contains(view.Problem, "does not have the permission “Input Monitoring”") {
		t.Errorf("%+v", view)
	}
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive needs the permission “Input Monitoring”." {
		t.Errorf("notice %+v", n)
	}
	b.checkMissingLanguage("Voxt 缺少“输入监控”权限")
	b.setAppLanguage("en")
	b.pump("English", func() bool { return i18n.Locale() == "en" })
	b.gateway.Allow(t, `{"accessibility": true}`)
	b.openSGLive(true)
	b.phase(sgliveFailed)
	if !strings.Contains(b.sgliveNow().Problem, "could not read which permissions") || len(b.gateway.Runs(t)) > 0 {
		t.Errorf("unreadable: %+v", b.sgliveNow())
	}
}
