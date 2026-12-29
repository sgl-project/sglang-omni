package main

// An app rule's sheet. It changes a draft, which Done saves; what is typed
// and the open dialogs stay in local UI state.

import (
	"fmt"
	"slices"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func appEnhancementSyncFields(state *appEnhancementGroupDetail, local *appEnhancementLocalUI) {
	if local.editFor == state.ID {
		return
	}
	local.editFor = state.ID
	local.name = state.Name
	local.urlIn, local.urlErr = state.URLInput, state.URLError
	local.keyCustom, local.keyErr = state.AutoKey.Custom, state.AutoKey.Error
	local.keyText = state.AutoKey.Text
	local.keySel = state.AutoKey.CurrentLabel
}

func appEnhancementEditor(c *ui.Context, state *appEnhancementEditorState, actions appEnhancementActions, local *appEnhancementLocalUI) {
	if state == nil {
		local.sheet.shown = false
		return
	}
	appEnhancementSyncFields(&state.appEnhancementGroupDetail, local)
	if local.appsOpen { // over it, then back
		return
	}
	if local.instruction.open {
		labTextSheet(c, &labSheetViewState{
			ID: state.ID, Title: i18n.T("Instruction for %s", state.Title), Sub: i18n.T("Added after your instructions"), Placeholder: state.PromptPlaceholder, Text: state.Prompt,
		}, &local.instruction, actions.setAppEnhancementGroupPrompt, nil)
		return
	}
	sheetFrame(c, "ae-sheet", &local.editing, &local.sheet, state.Heading, state.Sub, 560, func() {
		pageScroll(c, "ae-sheet-body").Grow(1).Shrink(1).MinHeight(0).Children(func() {
			ui.Column(c).Gap(px(c.Theme(), 14)).Children(func() {
				settingGroup(c, "", func() { appEnhancementRuleRows(c, state, actions, local) })
				settingGroup(c, "", func() { appEnhancementWriteRows(c, state, actions, local) })
			})
		})
	}, func() {
		if sheetButton(c, ui.Button(c.Key("cancel"), i18n.T("Cancel"))).Clicked() {
			local.editing = false
		}
		done := i18n.T("Done")
		if state.New {
			done = i18n.T("Add rule")
		}
		if sheetButton(c, primaryButton(c.Key("done"), done)).Clicked() {
			actions.saveAppEnhancementGroup()
		}
	})
}

// appEnhancementRuleRows say what the rule is, and where it works.
func appEnhancementRuleRows(c *ui.Context, state *appEnhancementEditorState, actions appEnhancementActions, local *appEnhancementLocalUI) {
	t := c.Theme()
	title := i18n.T("Use this rule")
	settingRow(c, "ae-on", title, "", func() {
		on := state.Enabled
		if toggle(c.Key("ae-enabled"), &on).Label(title).Changed() {
			actions.setAppEnhancementGroupEnabled(state.ID, on)
		}
	})
	settingRow(c, "ae-name-row", i18n.T("Name"), "", func() {
		if ui.TextInput(c.Key("ae-name"), &local.name).Label(i18n.T("Rule name")).Width(px(t, 220)).Changed() {
			actions.setAppEnhancementGroupName(state.ID, local.name)
		}
	})
	settingRowNote(c, "ae-apps-row", i18n.T("Apps and websites"), state.Where, func() {
		if ui.Button(c.Key("ae-add-app"), i18n.T("Add…")).Label(i18n.T("Add apps and websites")).Clicked() {
			actions.openAppEnhancementApps()
		}
	})
	settingRow(c, "ae-use", i18n.T("Use for"), "", func() {
		menuFace(c, ui.Button(c.Key("ae-features"), "").Label(i18n.T("Use for")), state.Use).Menu(func(menu *ui.Menu) {
			for _, feature := range state.Features {
				if menu.Item(feature.Label).Checked(feature.Checked).Chosen() {
					actions.setAppEnhancementGroupFeature(state.ID, feature.ID, !feature.Checked)
				}
			}
		})
	})
}

// appEnhancementWriteRows are how it writes there.
func appEnhancementWriteRows(c *ui.Context, state *appEnhancementEditorState, actions appEnhancementActions, local *appEnhancementLocalUI) {
	t := c.Theme()
	navRow(c, "ae-instruction", i18n.T("Instruction"), i18n.T("Added after your instructions"), state.Facts[0].Text, func() { local.instruction.edit(state.ID) })
	if state.TranscribeCleanup != "" {
		title := i18n.T("LLM polish in these apps")
		settingRowNote(c, "ae-cleanup", title, i18n.T("Transcribe only"), func() {
			choices := []string{i18n.T("Same as Transcribe"), i18n.T("Always"), i18n.T("Never")}
			values := []string{"default", "on", "off"}
			selected := choices[max(slices.Index(values, state.TranscribeCleanup), 0)]
			if ui.Select(c.Key("ae-cleanup-sel"), &selected, choices).Label(title).Width(px(t, 180)).Changed() {
				actions.setAppEnhancementGroupTranscribeCleanup(state.ID, values[slices.Index(choices, selected)])
			}
		})
	}
	appEnhancementAutoKeyEditor(c, &state.appEnhancementGroupDetail, actions, local)
}

func appEnhancementApps(c *ui.Context, state *appEnhancementGroupDetail, actions appEnhancementActions, iconSource appEnhancementIconSource) {
	theme := c.Theme()
	colors := tok(theme)
	sectionTitleTip(c, i18n.T("Apps"), i18n.T("A browser added here covers the websites no website rule matches."))
	card(c.Key("ae-apps")).Gap(px(theme, sp1)).Children(func() {
		if len(state.Apps) == 0 {
			caption(c, i18n.T("No apps yet."))
		}
		for _, app := range state.Apps {
			ui.Row(c.Key("ae-app-" + app.Ref.BundleID)).Gap(px(theme, sp2)).AlignItems(ui.Center).MinHeight(px(theme, 28)).Children(func() {
				appIcon(c, iconSource, app.Ref, 20, true)
				ui.Text(c, app.Ref.Name).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1)
				truncText(c, app.Ref.BundleID).FontSize(px(theme, fsCaption)).TextColor(colors.Text3).Grow(1)
				if app.Browser {
					tagChip(c, i18n.T("Browser"))
				}
				if iconButton(c.Key("remove"), icons.Close, i18n.T("Remove %s", app.Ref.Name)).Clicked() {
					actions.removeAppEnhancementApp(state.ID, app.Ref.BundleID)
				}
			})
		}
	})
}

func appEnhancementURLs(c *ui.Context, state *appEnhancementGroupDetail, actions appEnhancementActions, local *appEnhancementLocalUI) {
	theme := c.Theme()
	colors := tok(theme)
	sectionTitleTip(c, i18n.T("Websites"), i18n.T("Match a site (github.com), part of it (github.com/acme/*) or its subdomains (*.notion.so). A website here wins over a rule for its browser."))
	card(c.Key("ae-urls")).Gap(px(theme, sp1)).Children(func() {
		if len(state.URLs) == 0 {
			caption(c, i18n.T("No website rules yet."))
		}
		for index, pattern := range state.URLs {
			ui.Row(c.Key(fmt.Sprintf("ae-url-%d", index))).Gap(px(theme, sp2)).AlignItems(ui.Center).MinHeight(px(theme, 28)).Children(func() {
				ui.Icon(c, icons.LinkMinimalistic2.Linear).Size(px(theme, 16), px(theme, 16)).TextColor(colors.Text2).Shrink(0)
				ui.Text(c, pattern.Text).Font("monospace").FontSize(px(theme, fsCaption)).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1)
				if pattern.Warning != "" {
					iconMark(c, icons.DangerTriangle, colors.Warning, pattern.Warning)
				} else if pattern.Canonical != "" {
					truncText(c, pattern.Canonical).FontSize(px(theme, fsCaption)).TextColor(colors.Text3)
				}
				ui.Spacer(c)
				if iconButton(c.Key("remove"), icons.Close, i18n.T("Remove %s", pattern.Text)).Clicked() {
					actions.removeAppEnhancementURL(state.ID, index)
				}
			})
		}
		ui.Row(c).Gap(px(theme, sp2)).AlignItems(ui.Center).Children(func() {
			input := ui.TextInput(c.Key("ae-url-in"), &local.urlIn).Label(i18n.T("New website rule")).Placeholder("github.com/acme/*").
				Font("monospace").Grow(1).MinWidth(0).MaxWidth(px(theme, 360))
			if input.Changed() {
				local.urlErr = ""
			}
			add := ui.Button(c.Key("ae-url-add"), i18n.T("Add")).Label(i18n.T("Add website rule")).Disabled(strings.TrimSpace(local.urlIn) == "")
			if add.Clicked() || input.Submitted() {
				actions.addAppEnhancementURL(state.ID, local.urlIn)
			}
		})
		if local.urlErr != "" {
			warnLine(c, local.urlErr)
		}
	})
}

func appEnhancementAutoKeyEditor(c *ui.Context, state *appEnhancementGroupDetail, actions appEnhancementActions, local *appEnhancementLocalUI) {
	theme := c.Theme()
	title := i18n.T("Then press")
	settingRow(c, "ae-key", title, "", func() {
		options := make([]string, len(state.AutoKey.Options))
		labels := make(map[string]string, len(state.AutoKey.Options))
		for index, option := range state.AutoKey.Options {
			options[index] = option.Label
			labels[option.Label] = option.Value
		}
		if local.keyCustom {
			local.keySel = state.AutoKey.CustomLabel
		} else if !slices.Contains(options, local.keySel) {
			local.keySel = state.AutoKey.CurrentLabel
		}
		if ui.Select(c.Key("ae-key-sel"), &local.keySel, options).Label(title).Width(px(theme, 180)).Changed() {
			if local.keySel == state.AutoKey.CustomLabel {
				local.keyCustom, local.keyText, local.keyErr = true, state.AutoKey.Value, ""
				return
			}
			actions.setAppEnhancementAutoKey(state.ID, labels[local.keySel])
		}
	})
	if !local.keyCustom {
		return
	}
	groupBlock(c, func() {
		input := ui.TextInput(c.Key("ae-key-custom"), &local.keyText).Placeholder(i18n.Platform("Command+Return", "Ctrl+Enter")).Label(i18n.T("Custom key after inserting")).Font("monospace").MaxWidth(px(theme, 300))
		if input.Submitted() || input.Changed() && !input.Focused() {
			actions.commitAppEnhancementCustomAutoKey(state.ID, local.keyText)
		}
		if local.keyErr != "" {
			warnLine(c, local.keyErr)
		} else {
			caption(c, i18n.Platform("Type the keys and press Return: Command+Return, Control+Return, Tab.", "Type the keys and press Enter: Ctrl+Enter, Shift+Enter, Tab."))
		}
	})
}
