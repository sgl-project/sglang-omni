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
	loginIs     bool
	search      string
	searchFocus bool
	find        finder // Return steps through the matches (find_marks.go)
	findN       int    // the matches in the names the section showed last
}

// settingsSectionIcon is a settings section's icon.
func settingsSectionIcon(id string) icons.Icon {
	switch id {
	case "languages":
		return icons.LineGlobe
	case "general":
		return icons.LineList
	case "models":
		return modelsIcon
	case "language-models":
		return remoteIcon
	case "permissions":
		return permissionsIcon
	case "audio":
		return icons.LineMicrophone
	case "shortcuts":
		return icons.LineKeyboard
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
		return icons.LineFlask
	case "app-enhancement":
		return appEnhancementIcon
	case "experiments":
		return icons.LineSliders
	case "appearance":
		return icons.LineContrast
	case "privacy":
		return icons.LineLock
	case "storage":
		return icons.LineStorage
	}
	return icons.LineInfo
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

// settingsPage is Settings (⌘,): a page over the one shown before, its
// sections in a column on its left.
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
	t := c.Theme()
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
		ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
			settingsNav(c, state, actions)
			// The section's name matching shows it whole; else its rows that match.
			query := f.search
			if settingsTextMatches(query, title, sectionEn) {
				query = ""
			}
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
					settingsFind.query, settingsFind.n, settingsFind.cur, settingsFind.reveal = fq, 0, f.find.cur, moved
					body := ui.Column(c).Gap(px(t, groupGap))
					body.Children(func() { settingsSection(c, r, state, actions, local) })
					settingsSearchQuery, settingsFind.query = "", ""
					if settingsFind.n != f.findN {
						f.findN = settingsFind.n
						c.AnimationFrame() // the count over the section shows it
					}
					if query != "" && settingsSearchHits == 0 { // its other parts (lists, cards) do not match either
						body.Invisible().Height(0)
						caption(c, i18n.T("Nothing in this section matches your search."))
					}
				})
			})
		})
	}).Grow(1).MinHeight(0)
}

// settingsGroups are the sections' groups in the settings' column.
func settingsGroups() []struct {
	title string
	ids   []string
} {
	return []struct {
		title string
		ids   []string
	}{
		{"", []string{"general", "shortcuts", "languages", "appearance"}},
		{i18n.T("Features"), []string{"transcribe", "translate", "rewrite", "meetings", labTasks, "sglive"}},
		{i18n.T("Voice and AI"), []string{"how-it-works", "audio", "models", "app-enhancement", "experiments"}},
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
		return i18n.T("Every feature uses these: a speech model hears, an AI service polishes")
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
		return i18n.T("Control this Mac with your voice")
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

// settingsNav is the column of sections, narrower in a small window.
func settingsNav(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions) {
	t := c.Theme()
	k := tok(t)
	w, _ := c.Size()
	cur := strings.TrimPrefix(state.Path, "/")
	cur, _, _ = strings.Cut(cur, "/")
	if cur == "language-models" {
		cur = "models"
	}
	ui.Scroll(c.Key("settings-nav")).Width(min(px(t, settingsNavW), w*0.24)).Shrink(0).BorderWidth(0, hairline, 0, 0).BorderColor(k.Line).Children(func() {
		ui.Column(c).Padding(px(t, 14), px(t, sp2)).Gap(px(t, 10)).Children(func() {
			for i, group := range settingsGroups() {
				ui.Column(c.Key(i)).Gap(1).Children(func() {
					if group.title != "" {
						ui.Text(c, group.title).FontSize(px(t, fsMicro)).FontWeight(600).TextColor(k.Text3).SingleLine().Padding(0, px(t, sp2), px(t, sp1))
					}
					for _, id := range group.ids {
						name := ""
						for _, s := range state.Sections {
							if s.ID == id {
								name = s.Title
							}
						}
						if name == "" {
							continue
						}
						b := ui.ButtonBase(c.Key("settings-"+id)).Height(px(t, 26)).Padding(0, px(t, sp2)).Gap(px(t, sp2)).Radius(px(t, radiusControl)).
							Justify(ui.Start).Label(name).Checked(cur == id)
						switch {
						case cur == id:
							b.Background(k.Pressed)
						case b.Hovered():
							b.Background(k.Hover)
						}
						b.Children(func() {
							ui.Icon(c, settingsSectionIcon(id).Linear).Size(px(t, 16), px(t, 16)).TextColor(k.Ink(.6)).Shrink(0)
							ui.Text(c, name).TextColor(k.Ink(.86)).SingleLine().Ellipsis("…").MinWidth(0).Grow(1)
						})
						if b.Clicked() {
							actions.navigate("/settings/" + id)
						}
					}
				})
			}
		})
	})
}

// settingsNavW is the width of the column of sections.
const settingsNavW = 214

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
		switch s.ID {
		case "languages":
			languageSettings(c, *state.General, actions, &local.Form.settingsGeneralLocalUI)
		case "general":
			generalSettings(c, *state.General, actions, &local.Form.settingsGeneralLocalUI)
		case "models":
			modelsSettingsSection(c, state.Models, actions, local.Models)
		case "language-models":
			if modelPagePrototypeEnabled && state.Models != nil {
				modelsSettingsSection(c, state.Models, actions, local.Models)
			} else {
				remoteSettingsView(c, state.Remote, actions, &local.Remote, settingsSectionWidth(c)) // remote_page.go
			}
		case "permissions":
			permissionsSettings(c, *state.Permissions, actions)
		case "audio":
			audioSettings(c, *state.Audio, actions, &local.Form.settingsAudioLocalUI)
		case "shortcuts":
			shortcutsSettings(c, *state.Shortcuts, actions, &local.Form.settingsShortcutsLocalUI)
		case "transcribe", "translate", "rewrite":
			featureSettings(c, state.Feature, *state.Choice, state.Lab, state.Test, actions, local.Feature(s.ID), local.Lab, local.Test)
		case "meetings":
			meetingSettings(c, *state.Meeting, *state.Choice, actions, local.Meeting, func() { actions.navigate("/settings/shortcuts") })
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
			appearanceSettings(c, *state.Appearance, actions, &local.Form.settingsAppearanceLocalUI)
			font := ""
			if state.Overlay != nil {
				overlaySettings(c, *state.Overlay, actions, &local.Form.ovStyle)
				font = state.Overlay.Font
			}
			textAndWindowSettings(c, *state.Appearance, font, actions, &local.Form.settingsAppearanceLocalUI)
			sidebarSettings(c, actions, &local.Form.settingsAppearanceLocalUI)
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
		return
	}
	ui.Text(c, i18n.T("There is no page at %s.", state.ShownPath)).TextColor(c.Theme().TextMuted)
}

func modelsSettingsSection(c *ui.Context, state *settingsModelsViewState, actions settingsDialogActions, local *modelsLocalUI) {
	if modelPagePrototypeEnabled {
		modelPagePrototypeSection(c, state, actions, local)
		return
	}
	onboardingBackBar(c, state.BackBar, actions)
	models := &state.Models
	settingGroup(c, i18n.T("AI services"), func() {
		services := configuredServices(&state.Services)
		for _, service := range services {
			remoteServiceRow(c, service, actions)
		}
		if len(services) > 1 {
			title, value := i18n.T("If one fails"), i18n.T("Never switches")
			if order := state.Fallback.Order; len(order) > 1 {
				names := make([]string, len(order))
				for i, row := range order {
					names[i] = row.Name
				}
				value = strings.Join(names, i18n.T(", "))
			}
			navRow(c, "models-order", title, i18n.T("Try the next, in your order. Each one asked gets the same text"), value, func() { local.orderOpen = !local.orderOpen })
			if local.orderOpen && settingsTextMatches(settingsSearchQuery, title) {
				groupBlock(c, func() { llmOrderList(c, state.Fallback, actions, &local.order) })
			}
		}
		note := ""
		if len(services) == 0 {
			note = i18n.T("Rewrite and Translate need one. Voxt sends it text, never your audio")
		}
		navRow(c, "models-add-service", i18n.T("Add an AI service…"), note, "", func() { actions.navigate("/settings/language-models") })
	})
	if models.NoRuntimeText != "" {
		pageNotice(c, "models-no-runtime", noticeWarn, i18n.T("Speech models can’t run here"), models.NoRuntimeText, nil)
	}
	settingGroup(c, i18n.T("Speech models"), func() {
		modelCards(c, models.ASR, actions, local)
		if models.Dictation != nil {
			modelCard(c, *models.Dictation, actions, local)
		}
		online := configuredServices(&state.RemoteCards)
		for _, service := range online {
			remoteServiceRow(c, service, actions)
		}
		title, value := i18n.T("Online speech services"), i18n.T("%d connected", len(online))
		if len(online) == 0 {
			value = i18n.X("speech services", "None")
		}
		navRow(c, "models-online", title, i18n.T("Your account at OpenAI, Doubao and others"), value, func() { local.onlineOpen = !local.onlineOpen })
		if local.onlineOpen && settingsTextMatches(settingsSearchQuery, title) {
			groupBlock(c, func() {
				remoteProviderCards(c, &state.RemoteCards, actions, settingsSectionWidth(c)-2*px(c.Theme(), sp3))
			})
		}
		keepModelsLoaded(c, &models.Advanced, actions, local)
	})
	if models.ShowLLM {
		settingGroup(c, i18n.T("Language models no longer used"), func() {
			groupBlock(c, func() { caption(c, i18n.T("Voxt no longer uses these. Delete them to free up space.")) })
			modelCards(c, models.LLM, actions, local)
		})
	}
}

// configuredServices are the services the user set up.
func configuredServices(cards *remoteCardsViewState) []remoteProviderCardState {
	var services []remoteProviderCardState
	for _, group := range cards.Groups {
		for _, card := range group.Cards {
			if card.Configured {
				services = append(services, card)
			}
		}
	}
	return services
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
