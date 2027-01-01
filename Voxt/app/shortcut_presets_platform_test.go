package main

import (
	"runtime"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestShortcutPresetsOnWindows: Windows never reports fn, so its pickers
// offer neither fn's preset nor the middle mouse's (fn⇧, fn⌃), and say
// nothing of the Globe key; settings brought from a Mac still name their
// preset.
func TestShortcutPresetsOnWindows(t *testing.T) {
	windows := offeredPresets("windows", settings.PresetOption)
	if slices.Contains(windows, settings.PresetFn) || slices.Contains(windows, settings.PresetMouseMiddle) {
		t.Errorf("windows offers %v", windows)
	}
	if got := offeredPresets("windows", settings.PresetFn); !slices.Contains(got, settings.PresetFn) {
		t.Errorf("windows on fn's preset offers %v, want fn kept", got)
	}
	if got := offeredPresets("darwin", ""); !slices.Equal(got, settings.Presets) {
		t.Errorf("macOS offers %v, want %v", got, settings.Presets)
	}
	if runtime.GOOS != "windows" {
		return
	}
	translator := i18n.NewTranslator("en")
	state := buildShortcutPresetPickerViewState(translator, settings.Defaults().Features, true, false)
	for _, option := range state.Options {
		if option.ID == settings.PresetFn || option.ID == settings.PresetMouseMiddle {
			t.Errorf("picker offers %s on windows", option.ID)
		}
	}
	f := settings.Defaults().Features
	settings.ApplyPreset(&f, settings.PresetFn)
	if state := buildShortcutPresetPickerViewState(translator, f, true, false); len(state.Warnings) != 0 {
		t.Errorf("windows fn preset warns of macOS: %q", state.Warnings)
	}
}
