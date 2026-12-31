package main

import "github.com/egoist/mygo/ui"

type settingsDemoRouter = ui.Router

func (host *meetingDemoHost) resetSettingsDemo(fixture meetingDemoFixture) {
	host.settingsOpen = false
	host.settingsRouter = ui.NewRouter("/general")
	host.settingsForm = settingsForm{}
	host.settingsStorageUI = settingsStorageLocalUI{}
	host.settingsMeetingUI = meetingSettingsUI{}

	if state := fixture.state.Settings; state != nil {
		host.settingsOpen = state.Open
		host.settingsRouter = ui.NewRouter(state.Path)
		if general := state.General; general != nil {
			host.settingsForm.settingsGeneralLocalUI = settingsGeneralLocalUI{
				language: general.Language, mainLanguage: general.MainLanguage, copyResult: general.CopyResult,
				menuBar: general.MenuBar, dock: general.Dock, closeToTray: general.CloseToTray, openAtLogin: general.OpenAtLogin,
			}
			host.settingsForm.loginIs = general.OpenAtLogin
		}
		if appearance := state.Appearance; appearance != nil {
			host.settingsForm.settingsAppearanceLocalUI = settingsAppearanceLocalUI{
				theme: appearance.Theme, scale: appearance.Scale, font: appearance.Font, reduceMotion: appearance.ReduceMotion,
				sidebar: append([]sidebarSetting(nil), appearance.Sidebar...),
			}
		}
		if privacy := state.Privacy; privacy != nil {
			host.settingsForm.settingsPrivacyLocalUI = settingsPrivacyLocalUI{
				keepHistory: privacy.KeepHistory, keepAudio: privacy.KeepAudio, logText: privacy.LogText, clearHistoryAsk: privacy.ClearHistoryAsk,
			}
			access := privacy.HistoryAccess
			host.historyAccessUI = historyAccessLocalUI{
				historyAccess: access.On, ask: access.Ask,
			}
		}
		if audio := state.Audio; audio != nil {
			host.settingsForm.settingsAudioLocalUI = settingsAudioLocalUI{muteOutput: audio.MuteOutput, voiceprintEnabled: audio.Voiceprint.Enabled}
		}
		if shortcuts := state.Shortcuts; shortcuts != nil {
		}
		if overlay := state.Overlay; overlay != nil {
			host.settingsForm.ovStyle = overlayForm{
				position: overlay.Position, opacity: overlay.Opacity, radius: overlay.Radius, margin: overlay.Margin,
				showTime: overlay.ShowTime, liveText: overlay.LiveText, liveLayout: overlay.LiveLayout, colors: overlay.Colors,
			}
		}
		if storage := state.Storage; storage != nil {
			host.settingsStorageUI = settingsStorageLocalUI{resetAsk: storage.ResetAsk, resetText: storage.ResetText}
		}
		if updates := state.Updates; updates != nil {
			host.updatesUI.autoCheck, host.updatesUI.autoInstall, host.updatesUI.beta =
				updates.AutoCheck, updates.AutoInstall, updates.Beta
		}
	}
	if state := fixture.state.MeetingSettings; state != nil {
		host.settingsMeetingUI = meetingSettingsUI{
			hide: state.HideFromSharing, detect: state.DetectMeetings, auto: state.AutoStart, captions: state.OfferCaptions,
			correction: speechContextState{text: state.CorrectionStyle},
		}
	}
	host.settingsDialogUI = settingsDialogLocalUI{
		Router: host.settingsRouter, Form: &host.settingsForm,
		HistoryAccess: &host.historyAccessUI, Storage: &host.settingsStorageUI, Updates: &host.updatesUI,
		Models: &host.modelsUI, Remote: remoteLocalUI{dialog: &host.remoteDialogUI},
		Feature: func(string) *featureUI { return &host.feature.local }, Meeting: &host.settingsMeetingUI,
		Lab: &host.lab, Test: &host.labTest.llmDebugUI, AppRules: &host.appEnhancementUI,
	}
}

func (host *meetingDemoHost) setAppLanguage(languageTag string) {
	host.record("setAppLanguage %s", languageTag)
}
func (host *meetingDemoHost) setChineseScript(script string) {
	host.record("setChineseScript %q", script)
}

func (host *meetingDemoHost) setMainLanguage(languageCode string) {
	host.record("setMainLanguage %s", languageCode)
}
func (host *meetingDemoHost) addOtherLanguage(languageCode string) {
	host.record("addOtherLanguage %s", languageCode)
}
func (host *meetingDemoHost) removeOtherLanguage(languageCode string) {
	host.record("removeOtherLanguage %s", languageCode)
}

func (host *meetingDemoHost) setMenuBar(on bool) { host.record("setMenuBar %t", on) }
func (host *meetingDemoHost) setDock(on bool)    { host.record("setDock %t", on) }

func (host *meetingDemoHost) setOpenAtLogin(on bool)  { host.record("setOpenAtLogin %t", on) }
func (host *meetingDemoHost) setTheme(theme string)   { host.record("setTheme %s", theme) }
func (host *meetingDemoHost) setReduceMotion(on bool) { host.record("setReduceMotion %t", on) }
func (host *meetingDemoHost) setSidebarVisible(path string, show bool) {
	host.record("setSidebarVisible %s %t", path, show)
}
func (host *meetingDemoHost) setNotesOn(on bool)    { host.record("setNotesOn %t", on) }
func (host *meetingDemoHost) setMeetingsOn(on bool) { host.record("setMeetingsOn %t", on) }
func (host *meetingDemoHost) setFeatureOn(id string, on bool) {
	host.record("setFeatureOn %s %t", id, on)
}
func (host *meetingDemoHost) setTasksFeatureOn(on bool) { host.record("setTasksFeatureOn %t", on) }
func (host *meetingDemoHost) setInterfaceScale(scale float64) {
	host.record("setInterfaceScale %g", scale)
}
func (host *meetingDemoHost) setFont(font string) {
	host.record("setFont %s", font)
}

func (host *meetingDemoHost) requestPermission(which string) {
	host.record("requestPermission %s", which)
}
func (host *meetingDemoHost) openPrivacy(_ permissionServices, url string) {
	host.record("openPrivacy %s", url)
}

func (host *meetingDemoHost) loadDevices()   { host.record("loadDevices") }
func (host *meetingDemoHost) restartHelper() { host.record("restartHelper") }
func (host *meetingDemoHost) addDevice(deviceID string) {
	host.record("addDevice %s", deviceID)
}
func (host *meetingDemoHost) moveDevice(deviceID string, delta int) {
	host.record("moveDevice %s %d", deviceID, delta)
}
func (host *meetingDemoHost) removeDevice(deviceID string) {
	host.record("removeDevice %s", deviceID)
}
func (host *meetingDemoHost) setMaxMinutes(minutes float64) {
	host.record("setMaxMinutes %g", minutes)
}
func (host *meetingDemoHost) chooseSoundSource(sourceID string) {
	host.record("chooseSoundSource %s", sourceID)
}
func (host *meetingDemoHost) chooseSoundPair(start, stop string) {
	host.record("chooseSoundPair %s %s", start, stop)
}
func (host *meetingDemoHost) previewSoundPair(start, stop string) {
	host.record("previewSoundPair %s %s", start, stop)
}
func (host *meetingDemoHost) stopPreview() { host.record("stopPreview") }

func (host *meetingDemoHost) setSoundVolume(volume int) { host.record("setSoundVolume %d", volume) }

func (host *meetingDemoHost) overlayEdited()           { host.record("overlayEdited") }
func (host *meetingDemoHost) openShortcutPermissions() { host.record("openShortcutPermissions") }

func (host *meetingDemoHost) setTaskModel(id string) { host.record("setTaskModel %s", id) }

func (host *meetingDemoHost) chooseTasksFolder()          { host.record("chooseTasksFolder") }
func (host *meetingDemoHost) setTaskBackup(on bool)       { host.record("setTaskBackup %t", on) }
func (host *meetingDemoHost) setTaskCapsule(on bool)      { host.record("setTaskCapsule %t", on) }
func (host *meetingDemoHost) setSGLiveOn(on bool)         { host.record("setSGLiveOn %t", on) }
func (host *meetingDemoHost) setSGLiveModel(code string)  { host.record("setSGLiveModel %q", code) }
func (host *meetingDemoHost) setSGLiveSteps(steps int)    { host.record("setSGLiveSteps %d", steps) }
func (host *meetingDemoHost) setSGLiveApproveAll(on bool) { host.record("setSGLiveApproveAll %t", on) }
func (host *meetingDemoHost) retryPictureCheck()          { host.record("retryPictureCheck") }
func (host *meetingDemoHost) allowSGLiveScreen()          { host.record("allowSGLiveScreen") }
func (host *meetingDemoHost) allowSGLiveHearing()         { host.record("allowSGLiveHearing") }
func (host *meetingDemoHost) openSGLiveBar()              { host.record("openSGLiveBar") }
func (host *meetingDemoHost) openSGLiveToSpeak()          { host.record("openSGLiveToSpeak") }
func (host *meetingDemoHost) closeSGLive()                { host.record("closeSGLive") }
func (host *meetingDemoHost) setSGLiveLargeBar(on bool)   { host.record("setSGLiveLargeBar %t", on) }
func (host *meetingDemoHost) setSGLivePolish(on bool)     { host.record("setSGLivePolish %t", on) }

func (host *meetingDemoHost) showTaskBackups(versions bool) {
	host.record("showTaskBackups %t", versions)
}
func (host *meetingDemoHost) checkTaskComputer(interactive bool) { host.record("checkTaskComputer") }
func (host *meetingDemoHost) showTaskComputerHelper()            { host.record("showTaskComputerHelper") }
func (host *meetingDemoHost) setTaskAccount(chrome bool)         { host.record("setTaskAccount %t", chrome) }
func (host *meetingDemoHost) setTaskRememberMail(on bool)        { host.record("setTaskRememberMail %t", on) }
func (host *meetingDemoHost) setTaskComputer(on bool)            { host.record("setTaskComputer %t", on) }
func (host *meetingDemoHost) setTaskPermission(mode string) {
	host.record("setTaskPermission %s", mode)
}
func (host *meetingDemoHost) revokeTaskPermissions() { host.record("revokeTaskPermissions") }

func (host *meetingDemoHost) setSessionsOn(on bool)  { host.record("setSessionsOn %t", on) }
func (host *meetingDemoHost) setKeepHistory(on bool) { host.record("setKeepHistory %t", on) }
func (host *meetingDemoHost) setKeepAudio(on bool)   { host.record("setKeepAudio %t", on) }
func (host *meetingDemoHost) showHistorySettings()   { host.record("showHistorySettings") }
func (host *meetingDemoHost) clearHistory()          { host.record("clearHistory") }
func (host *meetingDemoHost) setLogText(on bool)     { host.record("setLogText %t", on) }

func (host *meetingDemoHost) openStorageFolder(directory string) {
	host.record("openStorageFolder %s", directory)
}
func (host *meetingDemoHost) chooseStorageDataFolder()  { host.record("chooseStorageDataFolder") }
func (host *meetingDemoHost) chooseStorageModelFolder() { host.record("chooseStorageModelFolder") }
func (host *meetingDemoHost) removePrevious()           { host.record("removePrevious") }
func (host *meetingDemoHost) dismissMoveFailure()       { host.record("dismissMoveFailure") }
func (host *meetingDemoHost) cancelStorageDataMove()    { host.record("cancelStorageDataMove") }
func (host *meetingDemoHost) cancelStorageModelMove()   { host.record("cancelStorageModelMove") }
func (host *meetingDemoHost) resetLook()                { host.record("resetLook") }
func (host *meetingDemoHost) resetSettings()            { host.record("resetSettings") }
func (host *meetingDemoHost) manageTransfer(in settingsTransferIntent) {
	host.record("manageTransfer %s", in.Op)
}
func (host *meetingDemoHost) exportLibrary(withKeys bool) { host.record("exportLibrary %t", withKeys) }
func (host *meetingDemoHost) importLibrary(withKeys bool) { host.record("importLibrary %t", withKeys) }
func (host *meetingDemoHost) askErase() {
	host.settingsStorageUI.resetAsk = "everything"
	host.settingsStorageUI.resetText = ""
	host.record("askErase")
}
func (host *meetingDemoHost) eraseAll() {
	host.settingsStorageUI.resetAsk = ""
	host.settingsStorageUI.resetText = ""
	host.record("eraseAll")
}
func (host *meetingDemoHost) setStorageModelBackup(on bool) {
	host.record("setStorageModelBackup %t", on)
}
func (host *meetingDemoHost) saveBundle()               { host.record("saveBundle") }
func (host *meetingDemoHost) openReport()               { host.record("openReport") }
func (host *meetingDemoHost) closeReport()              { host.record("closeReport") }
func (host *meetingDemoHost) reportBug(_ aboutServices) { host.record("reportBug") }
func (host *meetingDemoHost) navigate(path string)      { host.record("navigate %s", path) }
func (host *meetingDemoHost) openPersonalDictionary()   { host.record("openPersonalDictionary") }
func (host *meetingDemoHost) chooseDevice(id string)    { host.record("chooseDevice %s", id) }

func (host *meetingDemoHost) setMeetingAutoStart(auto bool) {
	host.record("setMeetingAutoStart %t", auto)
}

func (host *meetingDemoHost) setCaptionOffer(on bool) { host.record("setCaptionOffer %t", on) }

func (host *meetingDemoHost) setMeetingDetect(detect bool) {
	host.record("setMeetingDetect %t", detect)
}

func (host *meetingDemoHost) setMeetingHideFromSharing(hideFromSharing bool) {
	host.record("setMeetingHideFromSharing %t", hideFromSharing)
}
func (host *meetingDemoHost) setMeetingASR(speechModelID string) {
	host.record("setMeetingASR %s", speechModelID)
}

func (host *meetingDemoHost) setMeetingLanguage(code string) {
	host.record("setMeetingLanguage %s", code)
}
func (host *meetingDemoHost) downloadMeetingSpeakerModel() {
	host.record("downloadMeetingSpeakerModel")
}
func (host *meetingDemoHost) setMeetingSpeakers(when string) {
	host.record("setMeetingSpeakers %s", when)
}
func (host *meetingDemoHost) setMeetingLLM(languageModelID string) {
	host.record("setMeetingLLM %s", languageModelID)
}

func (host *meetingDemoHost) answerShortcutPrompt() { host.record("answerShortcutPrompt") }
func (host *meetingDemoHost) openShortcutPromptLink(_ shortcutPromptServices, link string) {
	host.record("openShortcutPromptLink %s", link)
}
func (host *meetingDemoHost) changeShortcutPrompt(path string) {
	host.record("changeShortcutPrompt %s", path)
}

func (host *meetingDemoHost) setCardTint(color string) {
	host.record("setCardTint %s", color)
}

func (host *meetingDemoHost) setPaletteColor(color string) {
	host.record("setPaletteColor %s", color)
}

func (host *meetingDemoHost) setMuteOutput(on bool) { host.record("setMuteOutput %t", on) }
func (host *meetingDemoHost) setVoiceprintEnabled(on bool) {
	host.record("setVoiceprintEnabled %t", on)
}
func (host *meetingDemoHost) setVoiceprintThreshold(threshold float64) {
	host.record("setVoiceprintThreshold %.2f", threshold)
}
func (host *meetingDemoHost) enrollVoiceprintSample() { host.record("enrollVoiceprintSample") }
func (host *meetingDemoHost) testVoiceprint()         { host.record("testVoiceprint") }
func (host *meetingDemoHost) clearVoiceprint()        { host.record("clearVoiceprint") }

func (host *meetingDemoHost) setProxyMode(mode int) { host.record("setProxyMode %d", mode) }
func (host *meetingDemoHost) setDownloadSource(source int) {
	host.record("setDownloadSource %d", source)
}
