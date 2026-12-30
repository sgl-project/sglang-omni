package proto

import "strings"

// ---- permissions.* ----

// PermissionsResult answers permissions.status and permissions.request.
// macOS checks the helper's permissions against Voxt.app, its
// responsible process: they are the app's.
type PermissionsResult struct {
	Microphone    string `json:"microphone"`    // a Perm* state
	Accessibility bool   `json:"accessibility"` // AXIsProcessTrusted: the event tap, AX reads, posting keys
	// SpeechRecognition is a Perm* state: macOS's speech recognition
	// (speech.recognize, System dictation); "" from a helper without it.
	SpeechRecognition string `json:"speechRecognition,omitempty"`
	// ScreenRecording: CGPreflightScreenCaptureAccess (screen.window);
	// absent while not allowed.
	ScreenRecording bool `json:"screenRecording,omitempty"`
	// InputMonitoring: CGPreflightListenEventAccess; absent while not allowed.
	InputMonitoring bool `json:"inputMonitoring,omitempty"`
	// SystemAudio is System Audio Recording as the helper's self-test found
	// it, PermGranted or PermDenied: in permissions.request {systemAudio}'s
	// answer only, as no call reads it; "" otherwise and from an older helper.
	SystemAudio string `json:"systemAudio,omitempty"`
}

// Microphone and Speech Recognition states.
const (
	PermGranted       = "granted"
	PermDenied        = "denied"
	PermNotDetermined = "notDetermined"
	PermRestricted    = "restricted"
)

// PermissionsRequestParams asks for one permission: the microphone and
// speech recognition show macOS's prompt once (answered when the user
// chose); accessibility shows
// the prompt that adds VoxtNew to the list in System Settings (answered
// at once: the user grants it there).
type PermissionsRequestParams struct {
	Permission string `json:"permission"` // PermissionMicrophone | PermissionAccessibility | PermissionSpeechRecognition | PermissionScreenRecording | PermissionInputMonitoring | PermissionSystemAudio
}

// Permissions, as in permissions.request and permission_denied's data.
const (
	PermissionMicrophone        = "microphone"
	PermissionAccessibility     = "accessibility"
	PermissionSpeechRecognition = "speechRecognition"
	PermissionScreenRecording   = "screenRecording" // asks once, adds Voxt to the list in System Settings, answers at once
	PermissionInputMonitoring   = "inputMonitoring" // as screenRecording; the helper needs it for nothing, SGLive does
	PermissionSystemAudio       = "systemAudio"     // the self-test (PermissionsResult.SystemAudio): asks once, answered when the user chose; macOS also asks on capture.system
)

// ---- app.* ----

// App is a running app (app.frontmost, app.activated, a hotkey's front).
type App struct {
	PID      int    `json:"pid"`
	BundleID string `json:"bundleId,omitempty"`
	Name     string `json:"name,omitempty"`
}

// Program is the program a Windows app runs, as lists name it (chrome for
// chrome.exe), from its path or else its Name: the Windows helper names an
// app by a hash of its path (win32.…), which no list can hold. Empty for
// an app of another system.
func Program(id, name, path string) string {
	if !strings.HasPrefix(id, "win32.") {
		return ""
	}
	if path != "" {
		name = path[strings.LastIndexAny(path, `\/`)+1:]
	}
	return strings.TrimSuffix(strings.ToLower(name), ".exe")
}

// ---- app.configure ----

// AppConfigureParams says which macOS apps the helper gives Chromium's
// AXManualAccessibility as they come to the front (once per process),
// besides the Electron apps it finds itself: Chromium builds a page's
// accessibility tree only when asked, and only a moment later, so
// browser.url and textio find it when a shortcut comes. The app sends its
// Chromium browsers (internal/appctx) while app enhancement is on; it
// replaces the last list, and a new helper has none. Windows acknowledges
// the list without retaining it: UIA needs no equivalent opt-in. The result is Empty.
type AppConfigureParams struct {
	ManualAccessibility []string `json:"manualAccessibility,omitempty"` // bundle ids
}

// ---- app.list ----

// AppListParams lists apps: the running ones (regular apps, with a Dock
// icon), and with Installed also those in /Applications,
// /System/Applications and ~/Applications (one level of folders down).
type AppListParams struct {
	Installed bool `json:"installed,omitempty"`
}

// AppListResult lists apps by name, each bundle id once.
type AppListResult struct {
	Apps []AppInfo `json:"apps"`
}

// AppInfo is an app the user may pick (App enhancement's members).
type AppInfo struct {
	BundleID string `json:"bundleId"`
	Name     string `json:"name"`
	Running  bool   `json:"running"`
	PID      int    `json:"pid,omitempty"`  // when running
	Path     string `json:"path,omitempty"` // its bundle
}

// ---- app.icons ----

// AppIconsParams asks for the icons of apps, as the Finder shows them:
// each by its bundle's Path when the app has it (app.list's), else the
// bundle the system finds for BundleID. At most MaxIcons apps a request;
// Size is the PNG's side in pixels (default 64, at most 256: 32 points at
// 2×).
type AppIconsParams struct {
	Apps []AppRef `json:"apps"`
	Size int      `json:"size,omitempty"`
}

// AppRef names an app for app.icons.
type AppRef struct {
	BundleID string `json:"bundleId"`
	Path     string `json:"path,omitempty"`
}

// AppIconsResult has an icon per app asked for, in its order.
type AppIconsResult struct {
	Icons []AppIcon `json:"icons"`
}

// AppIcon is an app's icon: PNG is absent when no bundle was found (the
// app was removed), and the app shows a generic icon.
type AppIcon struct {
	BundleID string `json:"bundleId"`
	PNG      []byte `json:"png,omitempty"` // base64 on the wire
}

// Icon sizes: the default and the largest side app.icons draws, and the
// most apps a request may name (a full answer stays far below MaxLine).
const (
	IconSize    = 64
	MaxIconSize = 256
	MaxIcons    = 48
)
