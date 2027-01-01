package main

// Settings → Shortcuts (/settings/shortcuts): the shortcut set, which changes
// several at once (internal/settings' Presets), every feature's shortcuts,
// and the keys to paste the last result and to cancel, with what hotkey.Check finds wrong: clashes,
// keys macOS uses, keys that need Accessibility while the event tap is
// missing, keys another ActNow app uses too. Every key changes here, under
// its row.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsShortcutsLocalUI struct {
	second bool // Second keys and press style shows them
}

// shortcutsSettings is the Shortcuts section of the settings.
func shortcutsSettings(c *ui.Context, state settingsShortcutsViewState, actions settingsShortcutsActions, local *settingsShortcutsLocalUI) {
	if !state.AccessibilityInstalled {
		pageNotice(c, "sc-no-tap", noticeWarn, i18n.T("Some shortcuts don’t work yet"), state.NoTapNotice, func() {
			if ui.Button(c.Key("sc-open-perms"), i18n.T("Open Permissions")).Clicked() {
				actions.openShortcutPermissions()
			}
		})
	}
	settingGroup(c, "", func() { shortcutPresetPicker(c, "sc", state.Preset, actions) })
	rows := func(recording bool) {
		for i := 0; i < len(state.Rows); {
			n := i + 1
			for n < len(state.Rows) && state.Rows[n].Feature == state.Rows[i].Feature {
				n++
			}
			if state.Rows[i].WhileRecording == recording {
				shortcutRow(c, state.Rows[i:n], state.AccessibilityInstalled, actions)
			}
			i = n
		}
	}
	settingGroupBy(c, i18n.T("Features"), func() {
		if state.StartStop {
			ui.Text(c, i18n.T("Press once to start, again to stop")).FontSize(fsCaption).FontWeight(400).TextColor(tok(c.Theme()).Text3).Margin(0, 10, 0, 0)
		}
	}, func() {
		rows(false)
		title := i18n.T("Second keys and press style")
		navRow(c, "sc-second", title, i18n.T("Another shortcut, a double tap or a long press"), "", func() { local.second = !local.second })
		if local.second && settingsTextMatches(settingsSearchQuery, title) {
			secondKeys(c, state, actions)
		}
	})
	settingGroup(c, i18n.T("Other"), func() {
		rows(true)
	})
	scaleShortcutSettings(c, state, actions)
}

func scaleShortcutSettings(c *ui.Context, state settingsShortcutsViewState, actions settingsShortcutsActions) {
	settingGroup(c, i18n.T("Main window"), func() {
		tip := i18n.Platform("Click to change. Press Delete to clear.", "Click to change. Press Backspace to clear.")
		for _, size := range state.ScaleKeys {
			settingRowWith(c, size.Key.ID, size.Key.Label, tip, "", func() {
				if size.Problem != "" {
					warnLine(c, size.Problem)
				}
			}, func() { keyButton(c, size.Key, actions) })
		}
		if state.CustomScaleKeys {
			navRow(c, "restore-scale-keys", i18n.T("Restore default size shortcuts"), "", "", actions.restoreScaleKeys)
		}
	})
}

// shortcutRow is a feature's shortcuts and their problems. A click on one opens its editor under the row.
func shortcutRow(c *ui.Context, keys []settingsShortcutRowViewState, accessibilityInstalled bool, actions keyActions) {
	t := c.Theme()
	first := keys[0]
	var problems []string
	note, needsAccess := "", false
	for _, key := range keys {
		problems = append(problems, key.Problems...)
		needsAccess = needsAccess || key.NeedsAccessibility
		if key.Triggered {
			note = key.TriggerText
		}
	}
	if first.Hint != "" {
		note = first.Hint
	}
	settingRowWith(c, "sc-"+first.Feature, first.Title, "", note, func() {
		if len(problems) > 0 {
			problemLines(c, problems) // feature_keys.go
		}
	}, func() {
		if needsAccess && !accessibilityInstalled {
			iconMark(c, icons.Accessibility, tok(t).Warning, i18n.T("Works only with Accessibility access."))
		}
		for _, key := range keys {
			keyButton(c, key.Key, actions)
		}
	})
}

// featureShortcutRows is the same row and recorder as Settings → Shortcuts,
// on a feature's own page.
func featureShortcutRows(c *ui.Context, state featureShortcutsViewState, actions keyActions) {
	if len(state.Rows) == 0 {
		return
	}
	settingGroup(c, "", func() {
		shortcutRow(c, state.Rows, state.HotkeysInstalled, actions)
	})
}

// secondKeys are the features' shortcuts with their press styles: another
// can be added, and removed.
func secondKeys(c *ui.Context, state settingsShortcutsViewState, actions settingsShortcutsActions) {
	t := c.Theme()
	for i := 0; i < len(state.Rows); {
		n := i + 1
		for n < len(state.Rows) && state.Rows[n].Feature == state.Rows[i].Feature {
			n++
		}
		keys := state.Rows[i:n]
		i = n
		added, more := state.Added[keys[0].Feature]
		if !more && !keys[0].Triggers {
			continue
		}
		groupBlock(c.Key("second-"+keys[0].Feature), func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				ui.Text(c, keys[0].Title).FontWeight(500).Grow(1)
				if more && ghostButton(c.Key("add"), i18n.T("Add a shortcut")).Label(i18n.T("Add a shortcut")+": "+keys[0].Title).Clicked() {
					actions.recordKeys(added.ID)
				}
			})
			for _, key := range keys {
				if !key.HasShortcut {
					continue
				}
				ui.Row(c.Key(key.Second.ID)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
					keyButton(c, key.Second, actions)
					trigger := key.Trigger
					if shortcutTrigger(c.Key("trig"), &trigger).Label(i18n.T("Trigger of shortcut %d", key.Index+1)).Changed() {
						actions.setShortcutTrigger(key.Second.ID, trigger)
					}
					ui.Spacer(c)
					if iconButton(c.Key("remove"), icons.TrashBinMinimalistic, i18n.T("Remove shortcut %d", key.Index+1)).Clicked() {
						actions.removeShortcut(key.Second.ID)
					}
				})
			}
			if added.Listening {
				ui.Row(c.Key("added")).Children(func() { keyButton(c, added, actions) })
			}
		})
	}
}

func shortcutPresetPicker(c *ui.Context, key string, state shortcutPresetPickerViewState, actions shortcutPresetActions) {
	t := c.Theme()
	selected := state.Selected
	options := make([]string, len(state.Options))
	selectedAbout := ""
	for index, option := range state.Options {
		options[index] = option.Title
		if option.Title == state.Selected {
			selectedAbout = option.About
		}
	}
	settingRow(c, key+"-preset", i18n.T("Shortcut set"), state.About, func() {
		if ui.Select(c.Key(key+"-preset-sel"), &selected, options).Label(i18n.T("Shortcut set")).Width(px(t, 220)).Changed() {
			for _, option := range state.Options {
				if option.ID != "" && option.Title == selected {
					actions.applyShortcutPreset(option.ID)
				}
			}
		}
	})
	if selectedAbout != "" && key == "ob" {
		caption(c, selectedAbout)
	}
	for _, warning := range state.Warnings {
		warnLine(c, warning)
	}
}
