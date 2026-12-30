package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
)

// TestMeetingDetectedOnWindows: the Windows helper names a recording app by
// a hash of its path (win32.…) and its program. The new Teams and Tencent
// Meeting are known by their program and asked about; Google Meet in Chrome
// is read through browser.url by the browser's program name; Slack, a chat
// app, waits as on a Mac.
func TestMeetingDetectedOnWindows(t *testing.T) {
	windowsApp := func(pid int, program string) proto.App {
		return proto.App{PID: pid, BundleID: "win32." + program + "0f3a", Name: program}
	}
	says := func(t *testing.T, a *app, apps ...proto.App) {
		t.Helper()
		timers := detectClock(t, a)
		m, err := proto.NewNotification(proto.MethodMicChanged, proto.MicUsers{Apps: apps})
		if err != nil {
			t.Fatal(err)
		}
		a.helperNotified(m)
		timers.advance(meetdetect.Hold)
	}

	a, _, _ := newTestApp(t)
	says(t, a, windowsApp(801, "ms-teams"))
	if !a.ask.view.Visible || a.ask.key != "ms-teams" {
		t.Fatalf("Teams on Windows: key %q, card %+v", a.ask.key, a.ask.view)
	}

	a, _, _ = newTestApp(t)
	says(t, a, windowsApp(802, "WeMeetApp"))
	if !a.ask.view.Visible || a.ask.key != "wemeetapp" {
		t.Fatalf("Tencent Meeting on Windows: key %q, card %+v", a.ask.key, a.ask.view)
	}

	a, fs, _ := newTestApp(t)
	appctx.Builtin = appctx.BuiltinOn("windows") // newTestApp's cleanup puts the Mac's back
	browserURLs(fs, map[string]string{"chrome": "https://meet.google.com/abc-defg-hij"})
	says(t, a, windowsApp(803, "chrome"))
	if !a.ask.view.Visible || a.ask.view.Detail != "Google Meet is using your microphone" {
		t.Fatalf("Google Meet in Chrome on Windows: %+v", a.ask.view)
	}

	a, _, _ = newTestApp(t)
	says(t, a, windowsApp(804, "slack"))
	if a.ask.view.Visible {
		t.Fatalf("Slack asked after a second: %+v", a.ask.view)
	}
	if got := meetdetect.WindowsKey("win32.77", proto.Program("win32.77", "Notepad", "")); got != "win32.77" {
		t.Errorf("Notepad's key %q", got)
	}
}
