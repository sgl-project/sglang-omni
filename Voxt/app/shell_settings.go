package main

// Settings: the settings dialog (⌘,) with its sections under
// /settings/{section}, and the theme. The dialog is AudioSmith's, with the sections
// every app of the family has and VoxtNew's own: Audio
// (settings_audio.go), Overlay style (settings_overlay.go) and the table
// of Shortcuts (settings_shortcuts.go), and a section for each feature
// (feature_page.go).

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// settingsForm is the settings pages' local UI state: the controls bind
// to these, and their changes go to the service.
type settingsForm struct {
	systemLocale string // mygo.App.Locale(), read when the window opens

	settingsGeneralLocalUI
	settingsAppearanceLocalUI
	settingsPrivacyLocalUI
	settingsAudioLocalUI
	settingsShortcutsLocalUI
	settingsTasksLocalUI
	settingsExperimentalLocalUI
	ovStyle overlayForm // settings_overlay.go

	// loginIs is whether macOS opens VoxtNew at login, as last read or
	// set: the setting changes it only when they differ.
	loginIs         bool
	search          string
	searchFocus     bool
	catalogSelected string // the Settings directory's keyboard selection
	find            finder // Return steps through the matches (find_marks.go)
	findN           int    // the matches the section and its global results showed last
	findJump        int    // a clicked result in the new section, independent of the old count
}

// settingsSectionIcon is a settings section's icon.
func settingsSectionIcon(id string) icons.Icon {
	switch id {
	case "languages":
		return icons.Settings
	case "general":
		return icons.ClipboardList
	case "models":
		return modelsIcon
	case "language-models":
		return remoteIcon
	case "permissions":
		return permissionsIcon
	case "audio":
		return icons.VoxtMicrophone
	case "shortcuts":
		return icons.Keyboard
	case "transcribe":
		return transcribeIcon
	case "translate":
		return translateIcon
	case "rewrite":
		return rewriteIcon
	case "meetings":
		return meetingIcon
	case labTasks:
		return tasksIcon
	case "sglive":
		return sgliveIcon
	case "how-it-works":
		return icons.TestTube
	case "app-enhancement":
		return appEnhancementIcon
	case "experiments":
		return icons.Tuning2
	case "appearance":
		return icons.Pallete2
	case "privacy":
		return icons.ShieldCheck
	case "storage":
		return icons.Database
	}
	return icons.InfoCircle
}

// applyTheme sets the frame's theme from the appearance settings: a
// forced light or dark theme, the UI scale, which grows the text and the
// spacing (sizes of our own scale with px), and the design tokens
// (ui_tokens.go) over MyGo's colours.
func applyTheme(c *ui.Context, theme string, scale float64, palette, readingFont string) {
	sys := c.Theme()
	th := *sys
	forceDark := theme == "dark" || theme == "black"
	if (theme == "light" && sys.Dark) || (forceDark && !sys.Dark) {
		if forceDark {
			th = *ui.DarkTheme()
		} else {
			th = *ui.LightTheme()
		}
		if s := c.Preferences().TextScale; s > 0 {
			th.FontSize *= s
		}
	}
	th.Spacing = controlSpacing
	if s := float32(scale); s > 0 && s != 1 {
		th.FontSize *= s
		th.Spacing *= s
	}
	styleThemeMode(&th, palette, theme == "black")
	th.Font = readingFont
	c.SetTheme(&th)
}

type settingsDialogLocalUI struct {
	Open          *bool
	Router        *ui.Router
	Form          *settingsForm
	HistoryAccess *historyAccessLocalUI
	Storage       *settingsStorageLocalUI
	Updates       *updatesLocalUI
	Models        *modelsLocalUI
	Remote        remoteLocalUI
	Feature       func(feature string) *featureUI
	Meeting       *meetingSettingsUI
	Lab           *labLocalUI
	Test          *llmDebugUI // of the section's instructions
	AppRules      *appEnhancementLocalUI
}

// settingsPage is a non-feature Settings section in the content area.
func settingsPage(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	if local.Storage != nil && (!state.Open || state.Storage == nil) {
		local.Storage.clearTransferPassword()
	}
	if !state.Open {
		return
	}
	if c.Shortcut(ui.Cmd, ui.KeyF) {
		local.Form.searchFocus = true
	}
	local.Router.View(c, func(r *ui.Route) {
		title, sectionEn := "", ""
		id := ""
		for _, s := range state.Sections {
			if r.Match("/" + s.ID) {
				id, title, sectionEn = s.ID, s.Title, s.English
			}
		}
		f := local.Form
		fq := strings.TrimSpace(f.search)
		moved := f.find.advance(f.findN)
		if f.findJump != 0 {
			f.find.cur, f.findJump, moved = f.findJump, 0, true
		}
		topBar(c, title, settingsSectionNote(id), func() {
			sf := f.find.keys(topSearch(c, "settings-search", &f.search, i18n.T("Find in settings")))
			if f.findN > 0 { // none: a row found by a hidden tip or its English name
				f.find.count(c, fq, f.findN)
			}
			if f.searchFocus {
				f.searchFocus = false
				sf.Focus()
			}
			if headerNav.back == nil && iconButton(c.Key("settings-close"), icons.Close, i18n.T("Close")).Shrink(0).Clicked() {
				*local.Open = false
			}
		})
		// The section's name matching shows it whole; else its rows that match.
		query := f.search
		// The General section's navigation keywords also include tray,
		// taskbar and login. Those words should narrow the page to a row.
		if id == "general" {
			sectionEn = "General"
		}
		if settingsTextMatches(query, title, sectionEn) {
			query = ""
		}
		settingsScroll(c, state, actions, local, query, fq, f.find.cur, f.findN, moved, func() {
			settingsSection(c, r, state, actions, local)
		})
	}).Grow(1).MinHeight(0)
}

// featureSettingsPage is a feature's ordinary top-level page. It reuses the
// same section body as Settings, but has no Settings search, close, or back
// chrome of its own.
func featureSettingsPage(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	id := strings.TrimPrefix(state.Path, "/")
	title := ""
	for _, section := range state.Sections {
		if section.ID == id {
			title = section.Title
			break
		}
	}
	topBar(c, title, settingsSectionNote(id), nil)
	settingsScroll(c, state, actions, local, "", "", 0, 0, false, func() {
		settingsSectionContent(c, id, state, actions, local)
	})
}

// settingsScroll is the one scrollable body used by Settings sections and
// top-level feature pages. body draws the section's existing controls.
func settingsScroll(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI, query, fq string, findCur, findN int, moved bool, body func()) {
	t := c.Theme()
	f := local.Form
	ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
		scrollContext := c
		if state.Storage != nil && state.Storage.Transfer != nil && state.Storage.Transfer.Expanded {
			query = ""
			if state.Storage.Transfer.Review {
				scrollContext = c.Key("st-transfer-review")
			}
		}
		ui.Scroll(scrollContext).Grow(1).MinWidth(0).MinHeight(0).Children(func() {
			ui.Column(c).FillWidth().MaxWidth(px(t, settingsContentMaxW+2*pagePadX)).AlignSelf(ui.Center).Padding(px(t, 22), px(t, pagePadX), px(t, 40)).Children(func() {
				settingsSearchQuery, settingsSearchHits = query, 0
				settingsFind.query, settingsFind.n, settingsFind.cur, settingsFind.reveal = fq, 0, findCur, moved
				column := ui.Column(c).Gap(px(t, groupGap))
				column.Children(body)
				settingsSearchQuery, settingsFind.query = "", ""
				if query != "" && settingsSearchHits == 0 { // its other parts (lists, cards) do not match either
					column.Invisible().Height(0)
					caption(c, i18n.T("Nothing in this section matches your search."))
				}
				settingsGlobalSearchResults(c, state, actions, local)
				if settingsFind.n != f.findN {
					f.findN = settingsFind.n
					c.AnimationFrame() // the count over the section shows it
				}
			})
		})
	})
}

// settingsCatalogPage is Settings (⌘,): a grouped directory in the content
// area. Feature pages are deliberately not repeated in this directory.
func settingsCatalogPage(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	topBar(c, i18n.T("Settings"), "", nil)
	t := c.Theme()
	k := tok(t)
	selected := &local.Form.catalogSelected
	ui.Column(c).Grow(1).MinHeight(0).Padding(px(t, 22), px(t, pagePadX), px(t, 40)).Children(func() {
		ui.Sidebar(c, selected, func() {
			for _, group := range settingsGroups() {
				rows := func() {
					for _, id := range group.ids {
						for _, section := range state.Sections {
							if section.ID != id {
								continue
							}
							path := settingsPath + "/" + id
							item := ui.SidebarItem(c, path, settingsSectionIcon(id).Get(path == *selected), section.Title)
							if path == *selected {
								// Back keeps this row selected for arrow navigation.
								// Clicking it again does not fire Sidebar.OnChange.
								item.Background(k.Pressed).FontWeight(600).OnClick(func() {
									actions.navigate(path)
								})
							}
						}
					}
				}
				if group.title == "" {
					rows()
					continue
				}
				ui.SidebarSection(c, group.title, nil, rows)
			}
		}).Grow(1).MinHeight(0).Background(ui.Transparent).Label(i18n.T("Settings")).OnChange(func() {
			actions.navigate(*selected)
		})
	})
}

// settingsGroups are the groups in the Settings directory. Feature pages
// have their own top-level destinations, so they are not repeated here.
func settingsGroups() []struct {
	title string
	ids   []string
} {
	return []struct {
		title string
		ids   []string
	}{
		{"", []string{"general", "shortcuts", "languages", "appearance"}},
		{i18n.T("ASR and LLM"), []string{"how-it-works", "audio", "models", "app-enhancement", "experiments"}},
		{i18n.T("Your data"), []string{"privacy", "storage"}},
		{i18n.Platform("This Mac", "This PC"), []string{"permissions", "about"}},
	}
}

// settingsSectionNote is the line under a section's title.
func settingsSectionNote(id string) string {
	switch id {
	case "language-models":
		return i18n.T("Connect one, and set the order to try them in")
	case "models":
		return i18n.T("A speech model transcribes your voice and an LLM polishes the text")
	case "general":
		return i18n.T("How Voxt starts, and where it shows")
	case "shortcuts":
		return i18n.T("A key for each feature, and keys while you record")
	case "transcribe":
		return i18n.T("Speak, and it’s typed where your cursor is")
	case "translate":
		return i18n.T("Speak, or select text, and get it in another language")
	case "rewrite":
		return i18n.T("Select text and say what to change, or ask it to write")
	case "meetings":
		return i18n.T("Records both sides of a call, then writes the summary")
	case labTasks:
		return i18n.Platform("Speak a task, and it works in a folder on your Mac", "Speak a task, and it works in a folder on your PC")
	case "sglive":
		return i18n.Platform("Control this Mac with your voice", "Control this PC with your voice")
	case "how-it-works":
		return i18n.T("Each feature: one model hears, one model polishes")
	case "app-enhancement":
		return i18n.T("Write differently in the apps you choose")
	case "experiments":
		return i18n.T("Not settled yet. They may change or go away")
	case "languages":
		return i18n.T("What you speak, and the language of Voxt’s menus")
	case "appearance":
		return i18n.T("The theme, the recording bar and how text looks")
	case "audio":
		return i18n.T("Which microphone Voxt hears, and the sounds it makes")
	case "privacy":
		return i18n.Platform("What leaves this Mac, and who can read your history", "What leaves this PC, and who can read your history")
	case "storage":
		return i18n.Platform("What Voxt keeps on this Mac", "What Voxt keeps on this PC")
	case "permissions":
		return i18n.Platform("What macOS lets Voxt do", "What Windows lets Voxt do")
	case "about":
		return i18n.T("Updates and help")
	}
	return ""
}

// settingsContentMaxW is the widest a section's settings read.
const settingsContentMaxW = 640

// settingsSection builds the section of the settings dialog r shows.
func settingsSection(c *ui.Context, r *ui.Route, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	// A section action changes the router before the next model rebuild.
	if state.Path != r.Path() {
		return
	}
	for _, s := range state.Sections {
		if !r.Match("/" + s.ID) {
			continue
		}
		r.Title(s.Title)
		settingsSectionContent(c, s.ID, state, actions, local)
		return
	}
	ui.Text(c, i18n.T("There is no page at %s.", state.ShownPath)).TextColor(c.Theme().TextMuted)
}

// settingsSectionContent builds one section; global search builds the others
// with the same rows, so its results cannot drift from the pages themselves.
func settingsSectionContent(c *ui.Context, id string, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	switch id {
	case "languages":
		languageSettings(c, *state.General, actions, &local.Form.settingsGeneralLocalUI)
	case "general":
		generalSettings(c, *state.General, actions, &local.Form.settingsGeneralLocalUI)
	case "models", "language-models":
		modelsSettingsSection(c, state.Models, actions, local.Models)
	case "permissions":
		permissionsSettings(c, *state.Permissions, actions)
	case "audio":
		audioSettings(c, *state.Audio, actions, &local.Form.settingsAudioLocalUI)
	case "shortcuts":
		shortcutsSettings(c, *state.Shortcuts, actions, &local.Form.settingsShortcutsLocalUI)
	case "transcribe", "translate", "rewrite":
		feature, choice, test := state.Feature, state.Choice, state.Test
		if saved := state.SearchSectionStates[id]; saved.Feature != nil {
			feature, choice, test = saved.Feature, saved.Choice, saved.Test
		}
		featureSettings(c, feature, *choice, state.Lab, test, actions, local.Feature(id), local.Lab, local.Test)
	case "meetings":
		choice := state.Choice
		if saved := state.SearchSectionStates[id]; saved.Choice != nil {
			choice = saved.Choice
		}
		meetingSettings(c, *state.Meeting, *choice, actions, local.Meeting)
		labMeetings(c, state.Lab, actions, local.Lab, state.Test, local.Test)
	case labTasks:
		settingGroup(c, "", func() {
			if len(state.Tasks.Models) > 0 {
				taskModelRow(c, state.Tasks, actions)
			}
			tasksSettings(c, *state.Tasks, actions, &local.Form.settingsTasksLocalUI)
		})
		labHear(c, state.Lab, actions, local.Lab, nil)
	case "how-it-works":
		labOverview(c, state.Lab, actions, local.Lab)
	case "app-enhancement":
		appEnhancementSection(c, state.AppRules, actions, local.AppRules)
	case "experiments":
		labExperiments(c, *state.Experiments, actions, &local.Form.settingsExperimentalLocalUI)
	case "sglive":
		sgliveSection(c, *state.SGLive, actions)
	case "appearance":
		appearanceSettings(c, *state.Appearance, actions, &local.Form.settingsAppearanceLocalUI, local.Form.ovStyle.opacity)
		font := ""
		if state.Overlay != nil {
			overlaySettings(c, *state.Overlay, actions, &local.Form.ovStyle)
			font = state.Overlay.Font
		}
		textAndWindowSettings(c, *state.Appearance, font, actions, &local.Form.settingsAppearanceLocalUI)
		sidebarSettings(c, *state.Appearance, actions, &local.Form.settingsAppearanceLocalUI)
	case "privacy":
		privacySettings(c, *state.Privacy, actions, &local.Form.settingsPrivacyLocalUI, local.HistoryAccess)
	case "storage":
		if state.Storage.Transfer == nil || !state.Storage.Transfer.Expanded {
			historyStorageSettings(c, *state.Privacy, actions, &local.Form.settingsPrivacyLocalUI)
		}
		storageSettings(c, *state.Storage, actions, local.Storage, func() {
			clearHistoryRow(c, actions, &local.Form.settingsPrivacyLocalUI)
		})
	case "about":
		updateSettingsSection(c, *state.Updates, state.About.Rows[0].Value, actions, local.Updates)
		aboutDiagnostics(c, *state.About, actions, func() {
			logsPreferences(c, actions, &local.Form.settingsPrivacyLocalUI)
		})
		aboutDetails(c)
	}
}

// settingsSheets are the section's own dialogs, over all of Settings.
func settingsSheets(c *ui.Context, state settingsDialogViewState, sheet *labSheetViewState, actions settingsDialogActions, lab *labLocalUI, rules *appEnhancementLocalUI, iconSource appEnhancementIconSource) {
	labTextSheet(c, sheet, &lab.sheet, actions.saveLabText, actions.restoreLabText)
	if state.Lab != nil {
		labChangesDialog(c, state.Lab, actions, lab)
	}
	if state.AppRules != nil {
		appEnhancementDialogs(c, state.AppRules, actions, rules, iconSource)
	}
}
