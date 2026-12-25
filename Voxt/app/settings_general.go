package main

// Settings → General (shell_settings.go): the app's language, the main and
// other languages, the menu bar and opening at login.

import (
	"slices"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsGeneralLocalUI struct {
	language      string
	mainLanguage  string
	copyResult    bool
	menuBar       bool
	dock          bool
	closeToTray   bool
	openAtLogin   bool
	sounds        bool
	languagesOpen bool // You also speak shows its list
}

func languageSettings(c *ui.Context, state settingsGeneralViewState, actions settingsGeneralActions, local *settingsGeneralLocalUI) {
	t := c.Theme()
	settingGroup(c, "", func() {
		title := i18n.T("You mostly speak")
		settingRow(c, "main-language", title, "", func() {
			options := settingsLanguageLabels(state.MainLanguageOptions)
			if ui.Select(c.Key("main-language-select"), &local.mainLanguage, options).Label(title).Width(px(t, 220)).Changed() {
				actions.setMainLanguage(settingsLanguageCode(local.mainLanguage, state.MainLanguageOptions))
			}
		})
		if chinese := state.Chinese; chinese != nil {
			title := i18n.T("Write Chinese in")
			settingRow(c, "chinese-script", title, "", func() {
				scripts := []string{"zh-Hans", "zh-Hant"}
				index := max(0, slices.Index(scripts, chinese.Written))
				if segmented(c.Key("chinese-script-seg"), &index, "简体", "繁體").Label(title).Changed() {
					actions.setChineseScript(scripts[index])
				}
			})
		}
		otherLanguagesRow(c, state, actions, local)
	})
	settingGroup(c, "", func() {
		title := i18n.T("Voxt’s language")
		settingRow(c, "language", title, i18n.T("Menus and windows"), func() {
			options := settingsLanguageLabels(state.LanguageOptions)
			if ui.Select(c.Key("language-select"), &local.language, options).Label(title).Width(px(t, 220)).Changed() {
				actions.setAppLanguage(settingsLanguageCode(local.language, state.LanguageOptions))
			}
		})
	})
}

func generalSettings(c *ui.Context, state settingsGeneralViewState, actions settingsDialogActions, local *settingsGeneralLocalUI) {
	settingGroup(c, "", func() {
		title := i18n.T("Open Voxt at login")
		settingRow(c, "open-at-login", title, i18n.T("So your shortcuts work after a restart"), func() {
			if toggle(c.Key("open-at-login-switch"), &local.openAtLogin).Label(title).Changed() {
				actions.setOpenAtLogin(local.openAtLogin)
			}
		})
		title = i18n.T("Show Voxt in")
		settingRowTip(c, "show-in", title, i18n.Platform("In the menu bar, the Dock, or both. Voxt keeps running when you close the window, so your shortcuts always work. Quit it from the menu", "In the tray, the taskbar, or both. Voxt keeps running when you close the window, so your shortcuts always work. Quit it from the menu"), func() {
			where := 2
			switch {
			case !state.Dock:
				where = 0
			case !state.MenuBar:
				where = 1
			}
			if segmented(c.Key("show-in-seg"), &where, i18n.Platform("Menu bar", "Tray"), i18n.Platform("Dock", "Taskbar"), i18n.T("Both")).Label(title).Changed() {
				actions.setMenuBar(where != 1)
				actions.setDock(where != 0)
			}
		})
	})
	settingGroup(c, "", func() {
		title := i18n.T("Sounds when recording starts and stops")
		settingRow(c, "recording-sounds", title, "", func() {
			if toggle(c.Key("recording-sounds-switch"), &local.sounds).Label(title).Changed() {
				actions.setRecordingSounds(local.sounds)
			}
		})
	})
	settingGroup(c, i18n.T("Getting started"), func() {
		navRow(c, "setup-guide", i18n.T("Setup guide"), i18n.T("Go through the first steps again. Nothing is reset"), "", actions.openOnboarding)
	})
	if tasks := state.Tasks; tasks != nil && len(tasks.Models) > 0 {
		settingGroup(c, i18n.T("Tasks"), func() { taskModelRow(c, tasks, actions) })
	}
	if settingsTextMatches(settingsSearchQuery, i18n.T("Save diagnostics…")) && ghostButton(c.Key("save-diagnostics"), i18n.T("Save diagnostics…")).Tooltip(i18n.T("Version, logs and settings")).Clicked() {
		actions.saveBundle()
	}
}

func settingsLanguageLabels(options []settingsLanguageViewState) []string {
	labels := make([]string, len(options))
	for index, option := range options {
		labels[index] = option.Label
	}
	return labels
}

func settingsLanguageCode(label string, options []settingsLanguageViewState) string {
	for _, option := range options {
		if option.Label == label {
			return option.Code
		}
	}
	return options[0].Code
}

// otherLanguagesRow is You also speak: the languages the user mixes in, each
// with ×, and Add (a menu of the languages left).
func otherLanguagesRow(c *ui.Context, state settingsGeneralViewState, actions settingsGeneralActions, local *settingsGeneralLocalUI) {
	t := c.Theme()
	k := tok(t)
	title, value := i18n.T("You also speak"), i18n.X("setting left empty", "None")
	if len(state.OtherLanguages) > 0 {
		value = strings.Join(settingsLanguageLabels(state.OtherLanguages), i18n.T(", "))
	}
	navRow(c, "other-languages", title, i18n.T("As many as you mix in. Polishing keeps them as you say them"), value, func() { local.languagesOpen = !local.languagesOpen })
	if !local.languagesOpen || !settingsTextMatches(settingsSearchQuery, title) {
		return
	}
	groupBlock(c, func() {
		ui.Row(c).Wrap().Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			for _, language := range state.OtherLanguages {
				ui.Row(c.Key("other-lang-"+language.Code)).Gap(px(t, 2)).AlignItems(ui.Center).Padding(px(t, 2), px(t, 2), px(t, 2), px(t, 10)).
					Radius(px(t, radiusControl)).Background(k.Fill).Shrink(0).Children(func() {
					ui.Text(c, language.Label).FontSize(px(t, fsCaption)).SingleLine()
					b := ui.ButtonBase(c.Key("remove")).Size(px(t, 20), px(t, 20)).Center().Radius(px(t, 4)).Label(i18n.T("Remove %s", language.Label)).Tooltip(i18n.T("Remove"))
					if b.Hovered() {
						b.Background(k.Pressed)
					}
					b.Children(func() { ui.Icon(c, icons.Close.Linear).Size(px(t, 12), px(t, 12)).TextColor(k.Text2) })
					if b.Clicked() {
						actions.removeOtherLanguage(language.Code)
					}
				})
			}
			if len(state.AvailableLanguages) == 0 {
				return
			}
			dropButton(c.Key("other-lang-add"), icons.Add, i18n.T("Add a language")).Shrink(0).Menu(func(m *ui.Menu) {
				for _, language := range state.AvailableLanguages {
					if m.Item(language.Label).Chosen() {
						actions.addOtherLanguage(language.Code)
					}
				}
			})
		})
	})
}
