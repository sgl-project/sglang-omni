package main

import (
	"runtime"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const (
	scaleIncrease = "scale-increase"
	scaleDecrease = "scale-decrease"
	scaleReset    = "scale-reset"
)

type scaleShortcut struct {
	id, title, text, problem string
	step                     int
	bindings                 []windowShortcut
}

func scaleKey(id string) bool {
	return id == scaleIncrease || id == scaleDecrease || id == scaleReset
}

// The window cannot distinguish the sides of a modifier or listen for fn.
// Keep the existing menu, editing and navigation keys available.
func scaleKeyProblem(translator *i18n.Translator, features settings.Features, id string, chord hotkey.Chord, others []scaleShortcut) string {
	binding := windowShortcutFor(chord.String())
	if binding == (windowShortcut{}) {
		return i18n.PlatformFor(translator, "Use a key with ⌘ or ⌃.", "Use a key with Ctrl.")
	}
	if hotkey.SystemShortcut(chord) != "" {
		return translator.X("shortcut", "Used by %s", uitext.SystemName())
	}
	if binding.reserved() {
		return translator.X("shortcut", "Used by %s", "Voxt")
	}
	if other := hotkey.TakenBy(features, "", -1, chord); other != "" {
		return translator.X("shortcut", "Used by %s", uitext.FeatureTitleFor(translator, other))
	}
	for _, other := range others {
		if other.id != id && slices.Contains(other.bindings, binding) {
			return translator.X("shortcut", "Used by %s", other.title)
		}
	}
	return ""
}

func (a *app) scaleKeyRefusal(id string, chord hotkey.Chord) string {
	return scaleKeyProblem(i18n.CurrentTranslator(), a.prefs.Features, id, chord, a.scaleShortcuts())
}

// Resolve window bindings only when preferences change. A global shortcut
// always wins, including one set after the user chose a window shortcut.
func (a *app) scaleShortcuts() []scaleShortcut {
	key := sheetCacheKey{settings: a.settingsRevision, locale: i18n.Locale()}
	if a.scaleKeysKey == key && a.scaleKeys != nil {
		return a.scaleKeys
	}
	translator := i18n.CurrentTranslator()
	overrides := a.prefs.General.ScaleKeys
	mod, plus := "Command+", "Shift+Command+="
	if runtime.GOOS != "darwin" {
		mod, plus = "Control+", "Control+Shift+="
	}
	var sizes []scaleShortcut
	add := func(id, title, override, symbol string, step int) {
		s := scaleShortcut{id: id, title: title, step: step}
		keys := override
		switch keys {
		case "off":
			s.text = translator.T("Not set")
			sizes = append(sizes, s)
			return
		case "":
			keys = mod + symbol
			s.text = i18n.Keys("⌘" + symbol)
		default:
			s.text = uitext.HotkeyTextFor(translator, keys)
		}
		chord, err := hotkey.Parse(keys)
		if err != nil {
			s.problem = translator.T("Can’t use that key")
		} else if s.problem = scaleKeyProblem(translator, a.prefs.Features, id, chord, sizes); s.problem == "" {
			s.bindings = []windowShortcut{windowShortcutFor(chord.String())}
		}
		sizes = append(sizes, s)
	}
	add(scaleIncrease, translator.T("Increase interface size"), overrides.Increase, "=", 1)
	add(scaleDecrease, translator.T("Decrease interface size"), overrides.Decrease, "-", -1)
	add(scaleReset, translator.T("Reset interface size"), overrides.Reset, "0", 0)

	// A free Shift+= is an alias of the default only. Never reclaim it
	// when Increase has been cleared, rebound, or displaced by another key.
	if overrides.Increase == "" && sizes[0].problem == "" {
		chord, _ := hotkey.Parse(plus)
		if scaleKeyProblem(translator, a.prefs.Features, scaleIncrease, chord, sizes) == "" {
			sizes[0].text = i18n.Keys("⌘+")
			sizes[0].bindings = append(sizes[0].bindings, windowShortcutFor(plus))
		}
	}
	a.scaleKeys, a.scaleKeysKey = sizes, key
	return sizes
}

func (a *app) saveScaleKey(id, keys string) {
	if keys == "" {
		keys = "off"
	}
	a.updateSettings(func(s *settings.Settings) {
		switch id {
		case scaleIncrease:
			s.General.ScaleKeys.Increase = keys
		case scaleDecrease:
			s.General.ScaleKeys.Decrease = keys
		case scaleReset:
			s.General.ScaleKeys.Reset = keys
		}
	})
}

func (a *app) restoreScaleKeys() {
	a.updateSettings(func(s *settings.Settings) { s.General.ScaleKeys = settings.ScaleKeys{} })
}
