package appctx

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// windowsBuiltin are the browsers Windows knows. The Windows helper names
// an app by a hash of its program's path (win32.…, helper-windows'
// stableAppID), which no list can hold, so a built-in browser is known by
// its program's name instead: chrome for chrome.exe (BrowserKey).
var windowsBuiltin = []Browser{
	{"chrome", "Google Chrome", Chromium},
	{"msedge", "Microsoft Edge", Chromium},
	{"brave", "Brave Browser", Chromium},
	{"vivaldi", "Vivaldi", Chromium},
	{"opera", "Opera", Chromium},
	{"chromium", "Chromium", Chromium},
	{"arc", "Arc", Chromium},
	{"firefox", "Firefox", Gecko},
	{"zen", "Zen", Gecko},
}

// BuiltinOn are the built-in browsers of goos ("windows", or a Mac's).
func BuiltinOn(goos string) []Browser {
	if goos == "windows" {
		return windowsBuiltin
	}
	return macBuiltin
}

// BrowserKey is the id an app is known by as a browser: on Windows a
// built-in browser's program (proto.Program); any other app, and every app
// elsewhere, keeps its own id.
func BrowserKey(id, name, path string) string {
	if program := proto.Program(id, name, path); program != "" && hasBrowser(windowsBuiltin, program) {
		return program
	}
	return id
}

// IsBrowserApp is IsBrowser for an app as the helper names it.
func IsBrowserApp(id, name, path string, custom []settings.Browser) bool {
	return IsBrowser(BrowserKey(id, name, path), custom)
}
