package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) shortcutsSettingsModel() settingsShortcutsViewState {
	return buildSettingsShortcutsViewState(i18n.CurrentTranslator(), settingsShortcutsStateInput{
		ScaleKeys: a.scaleShortcuts(), CustomScaleKeys: a.prefs.General.ScaleKeys != (settings.ScaleKeys{}),
		Features: a.prefs.Features, AccessibilityInstalled: a.hotkeys.Installed, Recording: a.keyRec.keyRecording,
	})
}

func (a *app) openShortcutPermissions() {
	a.navigate("/settings/permissions")
}

func (a *app) openShortcutFeature(path string) {
	a.navigate(path)
}

// applyShortcutPreset gives the shortcuts the user did not change preset's
// keys, or says that there are none.
func (a *app) applyShortcutPreset(preset string) {
	if features := a.prefs.Features; !settings.ApplyPreset(&features, preset) {
		a.toast(i18n.T("You changed every shortcut yourself, so the preset leaves them as they are."))
		return
	}
	a.updateSettings(func(current *settings.Settings) { settings.ApplyPreset(&current.Features, preset) })
}
