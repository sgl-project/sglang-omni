package appctx

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// onMac has the test see a Mac's built-in browsers.
func onMac(t *testing.T) {
	t.Helper()
	was := Builtin
	Builtin = BuiltinOn("darwin")
	t.Cleanup(func() { Builtin = was })
}

// TestWindowsBrowsers: on Windows an app's id is a hash of its path, so the
// built-in browsers are known by their program's name, from the path or the
// name the helper gives (chrome.exe, msedge.exe); other apps, and every app
// on a Mac, keep their own id.
func TestWindowsBrowsers(t *testing.T) {
	was := Builtin
	Builtin = BuiltinOn("windows")
	t.Cleanup(func() { Builtin = was })
	for _, tc := range []struct{ id, name, path, want string }{
		{"win32.0f3a", "chrome", "", "chrome"},
		{"win32.0f3a", "", `C:\Program Files\Google\Chrome\Application\chrome.exe`, "chrome"},
		{"win32.77aa", "MSEDGE", "", "msedge"},
		{"win32.77aa", "Microsoft Edge", `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`, "msedge"},
		{"win32.1b2c", "firefox", "", "firefox"},
		{"win32.9d9d", "slack", `C:\Users\u\AppData\Local\slack\slack.exe`, "win32.9d9d"},
		{"win32.9d9d", "", "", "win32.9d9d"},
		{"com.google.Chrome", "Google Chrome", "", "com.google.Chrome"},
	} {
		key := BrowserKey(tc.id, tc.name, tc.path)
		if key != tc.want {
			t.Errorf("BrowserKey(%q, %q, %q) = %q, want %q", tc.id, tc.name, tc.path, key, tc.want)
		}
	}
	if !IsBrowser(BrowserKey("win32.0f3a", "chrome", ""), nil) || !IsBuiltin("msedge") || IsBrowser(BrowserKey("win32.9d9d", "slack", ""), nil) {
		t.Error("Chrome and Edge are not Windows's built-in browsers, or Slack is")
	}
	if IsBuiltin("com.apple.Safari") {
		t.Error("Safari is built in on Windows")
	}
	// A browser the user added keeps its own id.
	if !IsBrowser("win32.4242", []settings.Browser{{BundleID: "win32.4242"}}) {
		t.Error("the user's browser")
	}
}
