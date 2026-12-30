package main

import (
	"cmp"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type permissionServices interface {
	OpenURL(url string)
}

// permissionsState is what the section last read.
type permissionsState struct {
	accessGuide *accessibilityGuide
	accessWatch accessibilityWatch
	permSys     permission.System
	perms       struct {
		mic     permission.State
		speech  permission.State
		access  bool
		screen  bool // Screen Recording, as the helper read it
		checked bool
		// systemAudioOpened: System Settings was opened from the System
		// Audio Recording row, so the self-test runs when Voxt is back.
		systemAudioOpened bool
		// systemAudioChecking: the self-test runs, so the row shows a spinner.
		systemAudioChecking bool
	}
	permissionsCache struct {
		key   permissionsCacheKey
		state permissionsViewState
		valid bool
	}
}

type permissionsCacheKey struct {
	locale        string
	microphone    permission.State
	speech        permission.State
	accessibility bool
	canScreen     bool
	noDictation   bool
	screen        bool
	systemAudio   string
	checking      bool
}

// permState is a permission.State from the helper's (proto.Perm*).
func permState(s string) permission.State {
	switch s {
	case proto.PermGranted:
		return permission.Granted
	case proto.PermDenied:
		return permission.Denied
	case proto.PermRestricted:
		return permission.Restricted
	case proto.PermNotDetermined:
		return permission.NotDetermined
	}
	return permission.Unknown
}

// helperPerms takes the helper's answer to permissions.*.
func (a *app) helperPerms(r proto.PermissionsResult, err error) {
	if err != nil {
		return // the section keeps what internal/permission read
	}
	a.perms.mic, a.perms.checked = permState(r.Microphone), true
	a.reportAccessibility(r.Accessibility)
	a.perms.screen = r.ScreenRecording
	if r.SpeechRecognition != "" {
		a.perms.speech = permState(r.SpeechRecognition)
	} else {
		// An older helper does not read it.
		a.perms.speech = a.permSys.SpeechRecognition()
	}
}

func (a *app) openPermissions() {
	if a.permSys == nil {
		a.permSys = permission.Native()
	}
}

func (a *app) permissionsModel() permissionsViewState {
	key := permissionsCacheKey{
		locale: i18n.Locale(), microphone: a.perms.mic, speech: a.perms.speech, accessibility: a.perms.access,
		systemAudio: a.prefs.Setup.SystemAudio, checking: a.perms.systemAudioChecking,
		canScreen: a.hstatus.Has(proto.MethodScreenWindow), screen: a.perms.screen, noDictation: a.noSystemDictation(),
	}
	if a.permissionsCache.valid && a.permissionsCache.key == key {
		return a.permissionsCache.state
	}
	state := buildPermissionsViewState(i18n.CurrentTranslator(), permissionsStateInput{
		Microphone: a.perms.mic, Accessibility: a.perms.access, SpeechRecognition: a.perms.speech,
		SystemAudio: a.prefs.Setup.SystemAudio, Checking: a.perms.systemAudioChecking,
		CanRecordScreen: key.canScreen, ScreenRecording: a.perms.screen, NoDictation: key.noDictation,
	})
	a.permissionsCache.key, a.permissionsCache.state, a.permissionsCache.valid = key, state, true
	return state
}

// recheckPermissions shows the permissions as the helper reads them, else
// as this process reads them. The two can disagree (#4365), so a recheck
// keeps what is shown until the helper answers.
func (a *app) recheckPermissions() { a.recheckPermissionsThen(nil) }

// systemAudioAsked is settings.Setup.SystemAudio when Voxt asked for System
// Audio Recording and the self-test could not tell.
const systemAudioAsked = "asked"

// checkPermissionsAgain is Check again: the permissions as read now and,
// once Voxt has asked for System Audio Recording, its self-test. macOS shows
// the test as recording for a moment, so it runs on a click only.
func (a *app) checkPermissionsAgain() {
	a.recheckPermissions()
	if a.prefs.Setup.SystemAudio != "" {
		a.askPermission(proto.PermissionSystemAudio, nil)
	}
}

// backFromSystemSettings runs when Voxt comes to the front: after Open
// System Settings on the System Audio Recording row, the self-test reads
// what the user chose there.
func (a *app) backFromSystemSettings() {
	if a.perms.systemAudioOpened {
		a.perms.systemAudioOpened = false
		a.askPermission(proto.PermissionSystemAudio, nil)
	}
}

// recheckPermissionsThen is recheckPermissions; then (nil: nothing) runs
// once the read is in a.perms, the helper's when it answers.
func (a *app) recheckPermissionsThen(then func()) {
	done := func() {
		if then != nil {
			then()
		}
	}
	own := func() {
		a.perms.mic, a.perms.checked = a.permSys.Microphone(), true
		a.reportAccessibility(a.permSys.AccessibilityTrusted())
		a.perms.speech = a.permSys.SpeechRecognition()
	}
	if !a.hstatus.Has(proto.MethodPermissionsStatus) {
		own()
		done()
		return
	}
	if !a.perms.checked {
		own() // something to show until the helper answers
	}
	helperCall(a, proto.MethodPermissionsStatus, nil, 5*time.Second, func(r proto.PermissionsResult, err error) {
		if err != nil {
			own()
		} else {
			a.helperPerms(r, nil)
		}
		done()
	})
}

// askPermission shows macOS's prompt for a permission
// (proto.Permission*), through the helper, else from here; then (nil:
// nothing) runs once it was answered.
func (a *app) askPermission(which string, then func()) {
	answered := func() {
		if then != nil {
			then()
		}
	}
	if which == proto.PermissionAccessibility && a.startAccessibilityGuide() {
		answered()
		return
	}
	if a.hstatus.Has(proto.MethodPermissionsRequest) {
		if which == proto.PermissionSystemAudio {
			if a.perms.systemAudioChecking {
				return // one self-test at a time; no caller of this one has a then
			}
			a.perms.systemAudioChecking = true
		}
		helperCall(a, proto.MethodPermissionsRequest, proto.PermissionsRequestParams{Permission: which}, 5*time.Minute, func(r proto.PermissionsResult, err error) {
			a.helperPerms(r, err)
			if which == proto.PermissionSystemAudio {
				a.perms.systemAudioChecking = false
				// None after an error or from an older helper: asked, but the self-test could not tell.
				found := cmp.Or(r.SystemAudio, systemAudioAsked)
				a.updateSettings(func(s *settings.Settings) { s.Setup.SystemAudio = found })
			}
			answered()
		})
		return
	}
	sys := a.permSys
	recheck := func(bool) { a.post(func() { a.recheckPermissionsThen(answered) }) }
	switch which {
	case proto.PermissionAccessibility:
		sys.PromptAccessibility()
		a.recheckPermissionsThen(answered)
	case proto.PermissionSpeechRecognition:
		a.async(func() { sys.RequestSpeechRecognition(recheck) })
	case proto.PermissionSystemAudio:
		answered() // only the helper can make the tap macOS asks on
	default:
		a.async(func() { sys.RequestMicrophone(recheck) })
	}
}

func (a *app) requestPermission(which string) {
	a.askPermission(which, nil)
}

// Wait for the microphone prompt to finish before opening Accessibility.
// A previously denied microphone has to be enabled in System Settings.
func (a *app) askRequired() {
	ask := func() {
		if !a.perms.access {
			a.askPermission(proto.PermissionAccessibility, nil)
		}
	}
	if a.perms.mic == permission.NotDetermined {
		a.askPermission(proto.PermissionMicrophone, ask)
		return
	}
	ask()
}

// Only Voxt's own rows can offer its bundle. Other callers open the
// same pane for a gateway or a separate computer-use helper.
func (a *app) openVoxtPrivacy(url string) {
	if url == privacyAccessibility && a.startAccessibilityGuide() {
		return
	}
	a.openPrivacy(browserServices{}, url)
}

// openPrivacy opens a pane of System Settings.
func (a *app) openPrivacy(services permissionServices, url string) {
	a.perms.systemAudioOpened = url == privacyAudioCapture
	url = systemSettingsURL(url)
	if a.win == nil {
		services.OpenURL(url)
		return
	}
	go mygo.Shell.OpenExternal(url)
}
