package uitext

import (
	"errors"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestHotkeyText(t *testing.T) {
	cases := map[string]string{
		"Fn":                   "fn",
		"Fn+Shift":             "fn ⇧",
		"RightCommand":         "Right ⌘",
		"RightOption":          "Right ⌥",
		"Control+Command+V":    "⌃⌘V",
		"Control+Option+Space": "⌃⌥Space",
		"Option+Space":         "⌥Space",
		"Escape":               "Esc",
		"Return":               "Return",
		"Control+Delete":       "⌃Delete",
		"Option+Tab":           "⌥Tab",
		"Fn+Space":             "fn Space",
		"Control+RightOption":  "⌃ Right ⌥",
		"Option+Shift":         "⌥⇧",
		"Fn+F5":                "fn F5",
		"Mouse3":               "Middle mouse button",
		"Option+Mouse4":        "⌥ Mouse button 4",
		"bogus":                "bogus",
	}
	if runtime.GOOS == "windows" {
		for keys, want := range map[string]string{
			"Fn+Shift": "fn Shift", "RightCommand": "Right Win", "RightOption": "Right Alt",
			"Control+Command+V": "Ctrl Win V", "Control+Option+Space": "Ctrl Alt Space", "Option+Space": "Alt Space",
			"Control+Delete": "Ctrl Delete", "Option+Tab": "Alt Tab", "Control+RightOption": "Ctrl Right Alt",
			"Option+Shift": "Alt Shift", "Option+Mouse4": "Alt Mouse button 4",
		} {
			cases[keys] = want
		}
	}
	for keys, want := range cases {
		if got := HotkeyText(keys); got != want {
			t.Errorf("HotkeyText(%q) = %q, want %q", keys, got, want)
		}
	}
}

func TestHotkeyTextExplicitLocale(t *testing.T) {
	previous := i18n.Locale()
	i18n.SetLocale("en")
	t.Cleanup(func() { i18n.SetLocale(previous) })
	want := "⌃删除"
	if runtime.GOOS == "windows" {
		want = "Ctrl 删除"
	}
	if got := HotkeyTextFor(i18n.NewTranslator("zh-Hans"), "Control+Delete"); got != want {
		t.Fatalf("HotkeyTextFor = %q, want %q", got, want)
	}
}

func TestParseErrorText(t *testing.T) {
	for keys, want := range map[string]string{
		"":         i18n.Platform("Type the keys, as in Control+Option+Space.", "Type the keys, as in Ctrl+Alt+Space."),
		"A+B":      "Only one key besides the modifiers.",
		"LeftFn":   "fn has no left or right side.",
		"Hyper+K":  i18n.Platform("Unknown key. Type the modifiers first, then one key, as in Fn, RightCommand, Control+Option+Space or Fn+F5.", "Unknown key. Type the modifiers first, then one key, as in RightAlt, Ctrl+Alt+Space or Ctrl+F5."),
		"Option+K": "",
	} {
		_, err := hotkey.Parse(keys)
		if got := ParseErrorTextFor(i18n.CurrentTranslator(), err); got != want {
			t.Errorf("%q: %q, want %q", keys, got, want)
		}
	}
	if ParseErrorTextFor(i18n.CurrentTranslator(), errors.New("x")) == "" {
		t.Error("unknown error has no text")
	}
}

func TestHotkeyGlyphs(t *testing.T) {
	cases := map[string]string{
		"Fn": "fn", "Fn+Shift": "fn ⇧", "Fn+Control": "fn ⌃", "Control+Command+V": "⌃⌘V",
		"RightCommand": "Right ⌘", "RightOption+Shift": "Right ⌥ ⇧", "Option+Space": "⌥Space", "": "—", "Command+Shift+k": "⇧⌘K",
	}
	if runtime.GOOS == "windows" {
		for keys, want := range map[string]string{
			"Fn+Shift": "fn Shift", "Fn+Control": "fn Ctrl", "Control+Command+V": "Ctrl Win V",
			"RightCommand": "Right Win", "RightOption+Shift": "Right Alt Shift", "Option+Space": "Alt Space", "Command+Shift+k": "Shift Win K",
		} {
			cases[keys] = want
		}
	}
	for keys, want := range cases {
		if got := HotkeyGlyphs(keys); got != want {
			t.Errorf("%q → %q, want %q", keys, got, want)
		}
	}
}

func TestShortcutTextExplicitLocale(t *testing.T) {
	previousLocale := i18n.Locale()
	i18n.SetLocale("en")
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	translator := i18n.NewTranslator("zh-Hans")
	want := "右 ⌥ 空格"
	if runtime.GOOS == "windows" {
		want = "右 Alt 空格"
	}
	if got := HotkeyTextFor(translator, "RightOption+Space"); got != want {
		t.Errorf("HotkeyTextFor = %q, want %q", got, want)
	}
	if got := keyGlyphFor(translator, "Space"); got != "空格" {
		t.Errorf("keyGlyphFor = %q", got)
	}
	if got := TriggerTextFor(translator, settings.TriggerDouble); got != "双击" {
		t.Errorf("TriggerTextFor = %q", got)
	}
	if got := FeatureTitleFor(translator, hotkey.Translate); got != "翻译" {
		t.Errorf("FeatureTitleFor = %q", got)
	}
	features := settings.Defaults().Features
	features.Transcribe.Hotkeys = []settings.Hotkey{
		{Keys: "RightOption", Trigger: settings.TriggerTap},
		{Keys: "RightOption", Trigger: settings.TriggerTap},
	}
	if got := HotkeyProblemsFor(translator, features, hotkey.Transcribe)[1]; len(got) != 1 || got[0] != "和快捷键 1 的按键相同" {
		t.Errorf("HotkeyProblemsFor = %q", got)
	}
	features.SessionsOn = true
	features.Sessions[0] = settings.Hotkey{Keys: "Control+Option+4", Trigger: settings.TriggerTap}
	features.Sessions[1] = features.Sessions[0]
	conflict := "切换到会话 2 用了相同的按键和触发方式，两者只有一个会生效"
	if got := HotkeyProblemsFor(translator, features, hotkey.Session1)[0]; !slices.Contains(got, conflict) {
		t.Errorf("session conflict = %q, want %q", got, conflict)
	}
}

// A second shortcut must not suggest the first one or another feature's keys.
func TestCustomFnAlternatives(t *testing.T) {
	if runtime.GOOS == "windows" {
		return // Windows reports ProblemNoFn instead.
	}
	f := settings.Defaults().Features
	f.Transcribe.Hotkeys = append(f.Transcribe.Hotkeys, settings.Hotkey{Keys: "Fn", Trigger: settings.TriggerLong})
	tr := i18n.NewTranslator("zh-Hans")
	if got := HotkeyProblemsFor(tr, f, hotkey.Transcribe)[1]; len(got) != 1 || !strings.Contains(got[0], "可以试试 ⌃⌥K") || strings.Contains(got[0], "右 ⌥") {
		t.Errorf("fn with Right Option taken: %q", got)
	}
	f.Note.Keys = "LeftControl+Option+K"
	if got := HotkeyProblemsFor(tr, f, hotkey.Transcribe)[1]; len(got) != 1 || !strings.Contains(got[0], "不执行任何操作") || strings.Contains(got[0], "可以试试") {
		t.Errorf("fn with both alternatives taken: %q", got)
	}
}

// TestSystemShortcutNamesOnWindows: a refused shortcut on Windows names
// Windows's feature, never macOS's (#6048: Win+Space was "Spotlight").
func TestSystemShortcutNamesOnWindows(t *testing.T) {
	tr := i18n.CurrentTranslator()
	codes := []string{hotkey.SystemSpotlight, hotkey.SystemFinderSearch, hotkey.SystemInputSource,
		hotkey.SystemAppSwitcher, hotkey.SystemWindows, hotkey.SystemEditing, hotkey.SystemWinKey}
	want := map[string]string{
		hotkey.SystemSpotlight:    "Windows search",
		hotkey.SystemFinderSearch: "File Explorer",
		hotkey.SystemWindows:      "Task view",
		hotkey.SystemWinKey:       "one of its Win key shortcuts",
	}
	for _, sys := range codes {
		got := systemShortcutNameOn("windows", tr, sys)
		if w, ok := want[sys]; ok && got != w {
			t.Errorf("Windows %s: %q, want %q", sys, got, w)
		}
		for _, mac := range []string{"Spotlight", "Finder", "input sources", "app switcher"} {
			if strings.Contains(got, mac) {
				t.Errorf("Windows %s: %q names macOS's %s", sys, got, mac)
			}
		}
	}
	if got := systemShortcutNameOn("darwin", tr, hotkey.SystemSpotlight); got != "Spotlight" {
		t.Errorf("macOS spotlight: %q", got)
	}
}

// TestWindowsKeyHintsParse: the keys the hints suggest on Windows are keys
// Voxt reads there (#6048: the hints named RightCommand and Option).
func TestWindowsKeyHintsParse(t *testing.T) {
	for _, keys := range []string{"Ctrl+Alt+Space", "RightAlt", "Ctrl+F5"} {
		if _, err := hotkey.Parse(keys); err != nil {
			t.Errorf("%s: %v", keys, err)
		}
	}
}
