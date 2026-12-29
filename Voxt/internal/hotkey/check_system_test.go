package hotkey

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSystemShortcutsByPlatform: each system's own shortcuts are recognized
// on it, and only there. #6048: on Windows the macOS table let Ctrl+C,
// Ctrl+V and Alt+Tab through (a matched shortcut swallows its keys, so
// copy and paste stopped in every app) and called Win+Space Spotlight.
func TestSystemShortcutsByPlatform(t *testing.T) {
	for _, tc := range []struct {
		keys          string
		darwin, win32 string
	}{
		{"Control+C", "", SystemEditing},
		{"Control+V", "", SystemEditing},
		{"Control+X", "", SystemEditing},
		{"Control+Z", "", SystemEditing},
		{"Control+Y", "", SystemEditing},
		{"Control+A", "", SystemEditing},
		{"LeftControl+S", "", SystemEditing},
		{"Option+F4", "", SystemEditing},
		{"Option+Tab", "", SystemAppSwitcher},
		{"Shift+Option+Tab", "", SystemAppSwitcher},
		{"Command+Tab", SystemAppSwitcher, SystemWindows},
		{"Command+Space", SystemSpotlight, SystemInputSource},
		{"Option+Command+Space", SystemFinderSearch, SystemWinKey},
		{"Control+Space", SystemInputSource, SystemInputSource},
		{"Command+S", SystemEditing, SystemSpotlight},
		{"Command+E", "", SystemFinderSearch},
		{"Command+C", SystemEditing, SystemWinKey},
		{"Command+V", SystemEditing, SystemWinKey},
		{"Command+L", "", SystemWinKey},
		{"Command+D", "", SystemWinKey},
		{"RightCommand+H", SystemEditing, SystemWinKey},
		{"Command+.", "", SystemWinKey},
		{"Shift+Command+S", "", SystemWinKey},
		{"Control+Shift+Escape", "", SystemWinKey},
		{"Command+`", SystemWindows, ""},
		{"Fn", SystemGlobe, ""},
		{"Globe", SystemGlobe, ""},
		{"Fn+Space", SystemInputSource, ""},
		{"Fn+Shift", "", ""},
		{"Fn+F5", "", ""},
		// Voxt's defaults and ordinary choices stay free on both.
		{settings.DefaultTranscribe, "", ""},
		{"Control+Option+R", "", ""},
		{"Control+Shift+F11", "", ""},
		{"Command+Shift+F", "", ""},
		{"F5", "", ""},
		{"RightOption", "", ""},
	} {
		c, err := Parse(tc.keys)
		if err != nil {
			t.Fatalf("%s: %v", tc.keys, err)
		}
		if got := systemShortcutOn("darwin", c); got != tc.darwin {
			t.Errorf("macOS %s: %q, want %q", tc.keys, got, tc.darwin)
		}
		if got := systemShortcutOn("windows", c); got != tc.win32 {
			t.Errorf("Windows %s: %q, want %q", tc.keys, got, tc.win32)
		}
	}
}

// TestCheckWindowsRefusesCopyAndPaste: Settings' check reports Ctrl+C on
// Windows as the system's (it was saved without a warning), and ⌘C on
// macOS, as before.
func TestCheckWindowsRefusesCopyAndPaste(t *testing.T) {
	f := settings.Defaults().Features
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Control+C"}}
	if ps := ProblemsOf(checkOn("windows", f), Transcribe)[0]; len(ps) != 1 || ps[0].Code != ProblemSystem || ps[0].System != SystemEditing {
		t.Errorf("Windows Ctrl+C: %+v", ps)
	}
	if ps := ProblemsOf(checkOn("darwin", f), Transcribe)[0]; len(ps) != 0 {
		t.Errorf("macOS Ctrl+C: %+v", ps)
	}
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Command+C"}}
	if ps := ProblemsOf(checkOn("darwin", f), Transcribe)[0]; len(ps) != 1 || ps[0].System != SystemEditing {
		t.Errorf("macOS ⌘C: %+v", ps)
	}
	if ps := ProblemsOf(checkOn("windows", settings.Defaults().Features), Transcribe)[0]; len(ps) != 0 {
		t.Errorf("Windows defaults: %+v", ps)
	}
}

// TestBuildLeavesWindowsEditingKeys: Ctrl+C saved before Settings refused
// it is bound to nothing on Windows, where a matched shortcut swallows its
// keys and copy would stop in every app, and the other shortcuts still
// work. macOS keeps a ⌘C the user chose, with its warning.
func TestBuildLeavesWindowsEditingKeys(t *testing.T) {
	f := settings.Defaults().Features
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Control+C"}, {Keys: "RightOption"}}
	ids := func(p Plan) []string {
		var out []string
		for _, b := range p.Bindings {
			out = append(out, b.ID)
		}
		return out
	}
	windows := ids(buildOn("windows", f, []string{Transcribe}))
	if slices.Contains(windows, ID(Transcribe, 0)) || !slices.Contains(windows, ID(Transcribe, 1)) {
		t.Errorf("Windows bindings %v: want no Ctrl+C, the right Alt still", windows)
	}
	for _, c := range buildOn("windows", f, []string{Transcribe}).Carbon {
		if c.ID == ID(Transcribe, 0) {
			t.Errorf("Windows registers Ctrl+C as a shortcut: %+v", c)
		}
	}
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Command+C"}}
	if mac := ids(buildOn("darwin", f, []string{Transcribe})); !slices.Contains(mac, ID(Transcribe, 0)) {
		t.Errorf("macOS bindings %v: want ⌘C kept", mac)
	}
}

// TestCheckWindowsFn: Windows never reports fn, so the presets it offers
// have none, and fn's preset brought from a Mac is reported on Windows
// (each of its fn shortcuts) and not on macOS.
func TestCheckWindowsFn(t *testing.T) {
	for _, preset := range settings.PresetsOn("windows") {
		f := settings.Defaults().Features
		settings.ApplyPreset(&f, preset)
		for _, p := range checkOn("windows", f) {
			if p.Code == ProblemNoFn {
				t.Errorf("Windows preset %s: %+v", preset, p)
			}
		}
	}
	for _, preset := range []string{settings.PresetFn, settings.PresetMouseMiddle} {
		if slices.Contains(settings.PresetsOn("windows"), preset) {
			t.Errorf("Windows offers preset %s", preset)
		}
		if !slices.Contains(settings.PresetsOn("darwin"), preset) {
			t.Errorf("macOS does not offer preset %s", preset)
		}
	}
	f := settings.Defaults().Features
	settings.ApplyPreset(&f, settings.PresetFn)
	noFn := map[string]bool{}
	for _, p := range checkOn("windows", f) {
		if p.Code == ProblemNoFn {
			noFn[p.Feature] = true
		}
	}
	if !noFn[Transcribe] || !noFn[Translate] || !noFn[Rewrite] || noFn[PasteLast] {
		t.Errorf("Windows fn preset: fn reported on %v", noFn)
	}
	if ps := checkOn("darwin", f); len(ps) != 0 {
		t.Errorf("macOS fn preset already warns in the picker: %+v", ps)
	}
}
