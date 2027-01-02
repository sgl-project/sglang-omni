package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func meetingDemoContent(host *meetingDemoHost, localize func()) mygo.Content {
	return ui.View(func(c *ui.Context) {
		if localize != nil {
			localize()
		}
		meetingDemoView(c, host)
	})
}

func meetingDemoView(c *ui.Context, host *meetingDemoHost) {
	fixture := host.current()
	ui.Column(c).Fill().Children(func() {
		ui.Row(c).Padding(8, 12).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
			if ghostButton(c.Key("demo-previous"), i18n.T("Back")).Clicked() {
				host.selectMeetingFixture(-1)
			}
			if ghostButton(c.Key("demo-next"), i18n.T("Continue")).Clicked() {
				host.selectMeetingFixture(1)
			}
			caption(c, fixture.name)
		})
		ui.Box(c).Grow(1).Children(func() {
			// Back or Continue above may have switched the fixture in this frame.
			fixture := host.current()
			switch fixture.state.Kind {
			case "page":
				meetingsPage(c, fixture.state.Page, host, &host.pageUI)
				meetingDeleteDialog(c, &host.pageUI, host)
				meetingImportDialog(c, host, &host.pageUI)
				meetingContextSheet(c, fixture.state.Page, host, &host.pageUI.context)
			case "overlay":
				state := host.overlayState(*fixture.state.Overlay)
				if state.Visible {
					model := meetingOverlayLayoutModel(state, host.overlayUI.menu, host.overlayUI.over, 0)
					meetingOverlayView(c, state, model, host, &host.overlayUI, meetingOverlayAnimation{}, host.faceStyle())
				}
			case "session-overlay":
				sessionDemoOverlayView(c, host)
			case "voice-primitives":
				voicePrimitivesDemo(c, *fixture.state.VoicePrimitives, &host.voiceDemoUI)
			case "meeting-ask":
				state := *fixture.state.Ask
				state.MenuOpen = host.askUI.menu
				ui.Box(c).Size(meetingAskFaceW+2*layout.Pad, float32(meetingAskHeight(state))).Children(func() {
					meetingAskView(c, state, host, meetingOverlayFaceStyle{alpha: 1, dark: host.overlayLook.Dark})
				})
			case "start":
				ui.Column(c).Padding(24).Children(func() {
					fillCard(c).Padding(16).Children(func() {
						ui.Text(c, fixture.state.Start.Text)
					})
				})
			case "history":
				historyPage(c, fixture.state.History, host, &host.historyUI, 800)
				historyDeleteDialog(c, &host.historyUI, host)
			case "history-settings":
				historySettingsDialog(c, fixture.state.HistorySettings, host, &host.historySettingsUI)
			case "history-access":
				ui.Scroll(c.Key("demo-history-access")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						settingGroup(c, i18n.T("Other programs"), func() { historyAccessSection(c, fixture.state.HistoryAccess, host, &host.historyAccessUI) })
					})
				})
			case "updates-settings":
				ui.Scroll(c.Key("demo-updates-settings")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						updateSettingsSection(c, *fixture.state.UpdatesSettings, "2.2.0", host, &host.updatesUI)
					})
				})
			case "updates-release":
				releaseDialog(c, *fixture.state.UpdatesRelease, host, &host.updatesUI)
			case "home":
				state := *fixture.state.Home
				homePage(c, &state, host)
			case "onboarding":
				onboardingView(c, *fixture.state.Onboarding, host, &host.onboardingUI)
			case "appenhance":
				state := host.appEnhancementState()
				ui.Scroll(c.Key("demo-app-rules")).Grow(1).Children(func() {
					pageColumn(c).Children(func() { appEnhancementSection(c, state, host, &host.appEnhancementUI) })
				})
				appEnhancementDialogs(c, state, host, &host.appEnhancementUI, host)
			case "dictionary":
				dictionaryPage(c, fixture.state.Dictionary, host, &host.dictionaryUI)
			case "notes":
				notesPage(c, fixture.state.Notes, host, &host.notesUI)
			case "snippets":
				snippetsPage(c, fixture.state.Snippets, host, &host.snipUI)
			case "sglive-page":
				sglivePage(c, fixture.state.SGLivePage, host)
			case "remote":
				local := remoteLocalUI{dialog: &host.remoteDialogUI}
				ui.Scroll(c.Key("demo-remote")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						remoteSettingsView(c, fixture.state.Remote, host, &local, 800)
					})
				})
				if fixture.state.Remote.Dialog != nil { // shell.go draws it over the window in the app
					remoteProviderDialogView(c, fixture.state.Remote.Dialog, host, local.dialog)
				}
			case "remote-cards":
				ui.Scroll(c.Key("demo-remote-cards")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						remoteProviderCards(c, fixture.state.RemoteCards, host, 800)
					})
				})
			case "remote-dialog":
				remoteProviderDialogView(c, fixture.state.RemoteDialog, host, &host.remoteDialogUI)
			case "remote-debug":
				state := host.remoteDebugState()
				llmDebugView(c, &state, host, &host.remoteDebugUI)
			case "models":
				state := host.modelsViewState()
				ui.Scroll(c.Key("demo-models")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						modelsSettingsSection(c, &settingsModelsViewState{Models: *state}, host, &host.modelsUI)
					})
				})
				// The app draws these over Settings (shell_controller.go).
				modelDeleteDialogs(c, &state.Delete, host, &host.modelsUI)
				networkDialog(c, &state.Network, host, &host.modelsUI)
				modelAssignmentDialog(c, state.Assignment, host, &host.modelsUI.assign)
			case "feature":
				state := *fixture.state.Feature
				lab := host.labState()
				ui.Scroll(c.Key("demo-feature")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						featureSettings(c, &state, modelChoiceViewState{Feature: state.Feature, ASR: state.Models.ASR, LLM: state.Models.LLM, ASRLabel: state.Models.ASRLabel, LLMLabel: state.Models.LLMLabel}, &lab, host.labTestState(fixture.state.Feature.Feature), host, &host.feature.local, &host.lab, &host.labTest.llmDebugUI)
					})
				})
			case "settings":
				state := *fixture.state.Settings
				sidebarFrame(c, &host.settingsNav, nil, nil, host, host, host, &host.navUI, func() {
					settingsPage(c, state, host, host.settingsDialogUI)
				})
			case "meeting-settings":
				ui.Scroll(c.Key("demo-meeting-settings")).Grow(1).Children(func() {
					pageColumn(c).Children(func() {
						meetingSettings(c, *fixture.state.MeetingSettings, host.meetingChoice(), host, &host.settingsMeetingUI)
					})
				})
			case "shortcut-prompt":
				shortcutPromptDialog(c, fixture.state.ShortcutPrompt, host)
			case "key-recorder":
				ui.Column(c).Padding(24).Children(func() {
					keyButton(c, *fixture.state.KeyRecorder, host)
				})
			case "shell":
				shellView(c, fixture.state.Shell, host, &host.shellUI, func() {
					ui.Column(c).Grow(1).Center().Children(func() { ui.Text(c, fixture.name) })
				}, func() {
					announcementDialog(c, fixture.state.Announcement, &host.announcementOpen)
				})
			case "shell-nav":
				sidebarFrame(c, fixture.state.Nav, fixture.state.Notices, nil, host, host, host, &host.navUI, func() {
					ui.Column(c).Grow(1).Center().Children(func() { ui.Text(c, fixture.name) })
				})
			case "shell-notices":
				ui.Column(c).Width(260).Padding(8).Children(func() {
					noticeStack(c, fixture.state.Notices, host)
				})
			case "shell-logs":
				logsView(c, fixture.state.Logs, host, &host.logsUI, false)
			case "shell-palette":
				ui.Column(c).Grow(1).Center().Children(func() { ui.Text(c, fixture.name) })
				paletteView(c, fixture.state.Palette, host, &host.paletteUI)
			case "shell-sheet":
				shortcutSheetView(c, fixture.state.Sheet, &host.sheetOpen)
			case "shell-announcement":
				announcementDialog(c, fixture.state.Announcement, &host.announcementOpen)
			}
		})
	})
}
