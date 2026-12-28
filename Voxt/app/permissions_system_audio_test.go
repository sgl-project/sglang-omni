package main

import (
	"encoding/json"
	"runtime"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
)

// TestPermissionsMeetingSystemAudio: Optional row for meeting system
// audio. macOS lists Voxt under System Audio Recording only once it was
// asked, so the row's Ask has the helper ask (#3948). No call reads the
// answer, so the helper's self-test tells it (#4953): on Ask, on Check
// again, and when Voxt is back from System Settings opened from the row,
// one at a time and with a spinner on the row meanwhile. Without the helper
// it asks nothing else.
func TestPermissionsMeetingSystemAudio(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows needs no permission: windows_words_test.go")
	}
	a, fs, tt := newTestApp(t)
	// Everything else allowed, so the row's Ask is the only one.
	allowed := proto.PermissionsResult{Microphone: proto.PermGranted, Accessibility: true, SpeechRecognition: proto.PermGranted, ScreenRecording: true}
	fs.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) { return allowed, nil }
	found := proto.PermGranted
	request := fs.handlers[proto.MethodPermissionsRequest]
	fs.handlers[proto.MethodPermissionsRequest] = func(raw json.RawMessage) (any, error) {
		// While the self-test runs the row says so, and asking again starts no second one.
		a.askPermission(proto.PermissionSystemAudio, nil)
		if !a.permissionsModel().SystemAudio.Checking {
			t.Error("the row does not show the self-test running")
		}
		_, err := request(raw)
		answer := allowed
		answer.SystemAudio = found
		return answer, err
	}
	a.navigate("/settings/permissions")
	frames(tt)
	if !hasExact(tt, "System audio recording") { // one line in English, so its ⓘ sits beside it
		t.Errorf("permissions: %q", firstTexts(tt))
	}
	// Its status and Ask sit side by side at the row's end, as on the other rows.
	name, _ := tt.Find("System audio recording")
	status, _ := tt.Find("Not asked yet")
	ask, _ := tt.Find("Allow…")
	if status.X < name.X+name.W || ask.X < status.X+status.W || ask.Y > status.Y+2 || ask.Y < status.Y-2 {
		t.Errorf("name at %v, status at %v, Ask at %v: want the status, then Ask, after the name", name, status, ask)
	}
	row := func(when, want string, open bool) {
		t.Helper()
		frames(tt)
		if !has(tt, want) || hasExact(tt, "Allow…") || has(tt, "Open System Settings") != open || hasExact(tt, "Checking…") {
			t.Errorf("%s: want %q, Open System Settings %v: %q", when, want, open, firstTexts(tt))
		}
	}
	click(t, tt, "Allow…")
	row("after Allow", "Allowed", false)
	if a.prefs.Setup.SystemAudio != proto.PermGranted {
		t.Errorf("kept %q", a.prefs.Setup.SystemAudio)
	}
	found = proto.PermDenied
	a.checkPermissionsAgain() // the setup guide's Check again
	frames(tt)
	row("after Check again", "Not allowed", true)
	a.perms.systemAudioChecking = true // as while it runs: a spinner for the status's icon, the rest as it was
	if !hasExact(tt, "Checking…") || !has(tt, "Not allowed") || !has(tt, "Open System Settings") {
		t.Errorf("while the self-test runs: %q", firstTexts(tt))
	}
	a.perms.systemAudioChecking = false
	// The test shows macOS's recording indicator: only a click runs it.
	a.recheckPermissions()
	a.backFromSystemSettings()
	click(t, tt, "Open System Settings")
	found = "" // an older helper: Voxt asked, but cannot tell
	a.backFromSystemSettings()
	row("back from System Settings", "Asked: check System Settings", true)
	if want := slices.Repeat([]string{proto.PermissionSystemAudio}, 3); !slices.Equal(fs.asked, want) {
		t.Errorf("asked %v, want %v", fs.asked, want)
	}
	a.ob.step = obPermissions // the setup guide's row says the same
	if p := a.onboardingViewStateForTranslator(i18n.CurrentTranslator()).Permissions; p == nil || p.SystemAudio.CanAsk || p.SystemAudio.Text != "Asked: check System Settings" {
		t.Errorf("setup guide after asking: %+v", p)
	}
	fs.set(helper.Status{State: helper.Failed, Reason: helper.FailCrashed})
	f := a.permSys.(*permission.Fake)
	f.Mic = permission.NotDetermined
	a.askPermission(proto.PermissionSystemAudio, nil)
	if len(fs.asked) != 3 || f.Prompted != 0 || f.Mic != permission.NotDetermined {
		t.Errorf("without the helper: asked %v, prompted %d, microphone %v", fs.asked, f.Prompted, f.Mic)
	}
}
