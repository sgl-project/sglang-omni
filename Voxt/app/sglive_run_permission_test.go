package main

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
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
	wording := "does not have the permission “Input Monitoring”"
	if runtime.GOOS == "windows" {
		wording = "could not start without “Input Monitoring”"
	}
	if view := b.sgliveNow(); view.Missing != proto.PermissionInputMonitoring || !strings.Contains(view.Problem, wording) {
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
