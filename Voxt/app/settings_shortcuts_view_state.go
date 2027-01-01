package main

import (
	"runtime"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type settingsShortcutRowViewState struct {
	Feature        string             `json:"feature"`
	Index          int                `json:"index"`
	WhileRecording bool               `json:"while_recording"` // a key for while you record, not a feature's own
	Title          string             `json:"title"`
	Icon           string             `json:"icon"`
	KeyText        string             `json:"key_text"`
	Hint           string             `json:"hint,omitempty"`
	TriggerText    string             `json:"trigger_text"`
	Triggered      bool               `json:"triggered,omitempty"` // pressed twice or held, not tapped
	Trigger        int                `json:"trigger"`
	Triggers       bool               `json:"triggers,omitempty"` // how it is pressed can be changed
	Key            keyButtonViewState `json:"key"`
	// Second is the same button under Second keys and press style.
	Second             keyButtonViewState `json:"second"`
	HasShortcut        bool               `json:"has_shortcut"`
	NeedsAccessibility bool               `json:"needs_accessibility"`
	Problems           []string           `json:"problems"`
}

type shortcutPresetOptionViewState struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	About string `json:"about"`
}

type shortcutPresetPickerViewState struct {
	Options  []shortcutPresetOptionViewState `json:"options"`
	Selected string                          `json:"selected"`
	About    string                          `json:"about"`
	Warnings []string                        `json:"warnings"`
}

type scaleKeyViewState struct {
	Key     keyButtonViewState `json:"key"`
	Problem string             `json:"problem,omitempty"`
}

type settingsShortcutsViewState struct {
	ScaleKeys              []scaleKeyViewState            `json:"scale_keys"`
	CustomScaleKeys        bool                           `json:"custom_scale_keys,omitempty"`
	AccessibilityInstalled bool                           `json:"accessibility_installed"`
	NoTapNotice            string                         `json:"no_tap_notice"`
	StrictShortcuts        bool                           `json:"strict_shortcuts"`
	ReturnFinishes         bool                           `json:"return_finishes"`
	Preset                 shortcutPresetPickerViewState  `json:"preset"`
	Rows                   []settingsShortcutRowViewState `json:"rows"`
	// Added are the buttons of each feature's next shortcut, by feature.
	Added map[string]keyButtonViewState `json:"added"`
}

type settingsShortcutsStateInput struct {
	ScaleKeys              []scaleShortcut
	CustomScaleKeys        bool
	Features               settings.Features
	AccessibilityInstalled bool
	Recording              keyRecording
}

func buildSettingsShortcutsViewState(translator *i18n.Translator, input settingsShortcutsStateInput) settingsShortcutsViewState {
	state := settingsShortcutsViewState{
		CustomScaleKeys:        input.CustomScaleKeys,
		Added:                  map[string]keyButtonViewState{},
		AccessibilityInstalled: input.AccessibilityInstalled,
		NoTapNotice:            translator.T("Without Accessibility, only shortcuts like %s work. fn, single modifiers, double taps and long presses need it.", uitext.HotkeyText("Control+Option+Space")),
		StrictShortcuts:        input.Features.StrictShortcuts,
		ReturnFinishes:         input.Features.ReturnFinishes,
		Preset:                 buildShortcutPresetPickerViewState(translator, input.Features, input.AccessibilityInstalled, false),
	}
	for _, feature := range append(append([]string{}, hotkey.Features...), hotkey.Note, hotkey.Meeting, hotkey.Task, hotkey.SGLive, hotkey.SGLiveStop, hotkey.PasteLast, hotkey.CancelID) {
		if feature == hotkey.Note && input.Features.IsHidden(settings.HideNotes) || feature == hotkey.Meeting && input.Features.IsHidden(settings.HideMeetings) ||
			feature == hotkey.Task && !input.Features.TasksOn || (feature == hotkey.SGLive || feature == hotkey.SGLiveStop) && !input.Features.SGLive.On {
			continue
		}
		state.Rows = append(state.Rows, buildSettingsShortcutRows(translator, input.Features, feature, input.Recording)...)
	}
	for _, feature := range hotkey.Features {
		id := hotkey.ID(feature, len(hotkey.HotkeysOf(input.Features, feature))) + "/new"
		state.Added[feature] = buildKeyButtonViewState(translator, input.Recording, id, uitext.FeatureTitleFor(translator, feature), "")
	}
	for _, size := range input.ScaleKeys {
		button := buildKeyButtonViewState(translator, input.Recording, hotkey.ID(size.id, 0), size.title, size.text)
		state.ScaleKeys = append(state.ScaleKeys, scaleKeyViewState{Key: button, Problem: size.problem})
	}
	return state
}

// buildSettingsShortcutRows is one feature's rows in both places its
// shortcuts are changed: Settings → Shortcuts and its own page.
func buildSettingsShortcutRows(translator *i18n.Translator, features settings.Features, feature string, recording keyRecording) []settingsShortcutRowViewState {
	bindings := hotkey.HotkeysOf(features, feature)
	if len(bindings) == 0 {
		return []settingsShortcutRowViewState{buildSettingsShortcutRow(translator, feature, 0, nil, nil, recording)}
	}
	problems := uitext.HotkeyProblemsFor(translator, features, feature)
	rows := make([]settingsShortcutRowViewState, 0, len(bindings))
	for index := range bindings {
		rows = append(rows, buildSettingsShortcutRow(translator, feature, index, &bindings[index], problems[index], recording))
	}
	return rows
}

func buildSettingsShortcutRow(translator *i18n.Translator, feature string, index int, binding *settings.Hotkey, problems []string, recording keyRecording) settingsShortcutRowViewState {
	icon := "transcribe"
	switch feature {
	case hotkey.Translate:
		icon = "translate"
	case hotkey.Rewrite:
		icon = "rewrite"
	case hotkey.PasteLast:
		icon = "paste"
	case hotkey.CancelID, hotkey.SGLiveStop:
		icon = "cancel"
	case hotkey.Note:
		icon = "note"
	}
	row := settingsShortcutRowViewState{
		Feature: feature, Index: index, WhileRecording: feature == hotkey.PasteLast || feature == hotkey.CancelID,
		Title: uitext.FeatureTitleFor(translator, feature),
		Icon:  icon, KeyText: translator.T("Not set"), Problems: problems,
	}
	switch feature {
	case hotkey.Note:
		row.Title = translator.T("Save a note")
	case hotkey.Meeting:
		row.Title = translator.T("Start or end a meeting")
	case hotkey.CancelID:
		row.Title = translator.T("Cancel")
	}
	if binding != nil {
		row.KeyText = uitext.HotkeyTextFor(translator, binding.Keys)
	} else if feature == hotkey.SGLiveStop {
		row.KeyText = uitext.HotkeyTextFor(translator, settings.DefaultCancel)
	}
	id := hotkey.ID(feature, index)
	row.Key = buildKeyButtonViewState(translator, recording, id, row.Title, row.KeyText)
	row.Second = buildKeyButtonViewState(translator, recording, id+"/second", translator.T("Shortcut %d", index+1)+": "+row.Title, row.KeyText)
	if binding == nil {
		return row
	}
	row.HasShortcut = true
	trigger := binding.Trigger
	if feature != hotkey.Meeting && feature != hotkey.Task && !slices.Contains(hotkey.Features, feature) {
		trigger = settings.TriggerTap
	}
	row.Trigger, row.Triggers = triggerIndex(trigger), feature == hotkey.Task || slices.Contains(hotkey.Features, feature)
	row.Triggered = trigger != "" && trigger != settings.TriggerTap
	if feature == hotkey.Task {
		switch trigger {
		case settings.TriggerLong:
			row.Hint = translator.T("Hold to record a task. Release to finish and review the draft.")
		case settings.TriggerDouble:
			if taskStopsWithSingleTap(binding.Keys) {
				row.Hint = translator.T("Double-tap to record a task. Press once to finish and review the draft.")
			} else {
				row.Hint = translator.T("Double-tap to record a task. Double-tap again to finish and review the draft.")
			}
		default:
			row.Hint = translator.T("Press once to record a task. Press again to finish and review the draft.")
		}
	}
	row.TriggerText = uitext.TriggerTextFor(translator, trigger)
	row.NeedsAccessibility = feature == hotkey.CancelID || hotkey.NeedsTap(*binding)
	return row
}

// presetTitleFor is a shortcut preset's name ("": custom), with the
// keys written as the platform writes them (uitext.HotkeyText).
func presetTitleFor(translator *i18n.Translator, preset string) string {
	switch preset {
	case settings.PresetOption:
		return translator.T("%s (default)", uitext.HotkeyTextFor(translator, "RightOption"))
	case settings.PresetFn:
		return translator.T("fn (Auralink's keys)")
	case settings.PresetCommand:
		return translator.T("%s combination", uitext.HotkeyTextFor(translator, "RightCommand"))
	case settings.PresetMouseMiddle:
		return translator.T("Middle mouse + %s", uitext.HotkeyTextFor(translator, "Fn+Shift"))
	}
	return translator.T("Custom")
}

// presetAboutFor is one line on who a preset suits (setup guide).
func presetAboutFor(translator *i18n.Translator, preset string) string {
	switch preset {
	case settings.PresetOption:
		return translator.T("%s: one-handed and Voxt's default. Good when fn is the Globe key or shared with Auralink.", uitext.HotkeyTextFor(translator, "RightOption"))
	case settings.PresetFn:
		return translator.T("fn: matches Auralink and many Voxt 1.x setups. Watch for clashes with the Globe key and input sources.")
	case settings.PresetCommand:
		return translator.T("%s combination: %s only, away from the letter keys. Good if you keep Option for typing.", uitext.HotkeyTextFor(translator, "RightCommand"), uitext.HotkeyTextFor(translator, "RightCommand"))
	case settings.PresetMouseMiddle:
		return translator.T("Middle mouse + %s: click the wheel to transcribe, %s to rewrite. Mouse shortcuts need Accessibility.", uitext.HotkeyTextFor(translator, "Fn+Shift"), uitext.HotkeyTextFor(translator, "Fn+Control"))
	}
	return ""
}

// offeredPresets are the presets the pickers offer on goos, and current
// when it is one goos cannot run (settings brought from a Mac), so the
// picker still names what the shortcuts are.
func offeredPresets(goos, current string) []string {
	offered := settings.PresetsOn(goos)
	if current != "" && !slices.Contains(offered, current) {
		offered = append(slices.Clone(offered), current)
	}
	return offered
}

func buildShortcutPresetPickerViewState(translator *i18n.Translator, features settings.Features, accessibilityInstalled, onboarding bool) shortcutPresetPickerViewState {
	current := settings.PresetOf(features)
	state := shortcutPresetPickerViewState{
		Selected: presetTitleFor(translator, current),
		About:    translator.T("Shortcuts you changed yourself stay as they are."),
	}
	if onboarding {
		state.About = translator.T("You can change them later in Settings › Shortcuts.")
	}
	for _, preset := range offeredPresets(runtime.GOOS, current) {
		state.Options = append(state.Options, shortcutPresetOptionViewState{
			ID: preset, Title: presetTitleFor(translator, preset), About: presetAboutFor(translator, preset),
		})
	}
	if current == "" {
		state.Options = append(state.Options, shortcutPresetOptionViewState{Title: presetTitleFor(translator, current)})
	}
	switch current {
	case settings.PresetFn:
		if runtime.GOOS == "windows" {
			break // the shortcut rows say fn never fires
		}
		state.Warnings = append(state.Warnings,
			translator.T("Auralink uses fn too, so while it runs, both apps react to these keys."),
			translator.T("macOS may react to fn too (the Globe key). If it gets in the way, set it to Do Nothing in System Settings → Keyboard."))
	case settings.PresetMouseMiddle:
		if !accessibilityInstalled {
			state.Warnings = append(state.Warnings, translator.T("Mouse-button shortcuts need Accessibility. Use Start in the guide, or grant it in Permissions."))
		}
	}
	return state
}
