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
				theme: appearance.Theme, scale: appearance.Scale, font: appearance.Font, sidebar: appearance.Sidebar, reduceMotion: appearance.ReduceMotion,
				opening: appearance.Opening, openingSpeed: float64(appearance.OpeningLength),
			}
		}
		if privacy := state.Privacy; privacy != nil {
			host.settingsForm.settingsPrivacyLocalUI = settingsPrivacyLocalUI{
				keepHistory: privacy.KeepHistory, keepAudio: privacy.KeepAudio, logText: privacy.LogText,
				sendWindow: privacy.SendWindow, sendClipboard: privacy.SendClipboard, sendClipboardWithSelection: privacy.SendClipboardWithSelection, clearHistoryAsk: privacy.ClearHistoryAsk,
			}
			access := privacy.HistoryAccess
			host.historyAccessUI = historyAccessLocalUI{
				historyAccess: access.On, historySelection: access.Selection, ask: access.Ask, listOpen: access.ListOpen,
			}
		}
		if audio := state.Audio; audio != nil {
			host.settingsForm.settingsAudioLocalUI = settingsAudioLocalUI{
				skipSilence: audio.SkipSilence, liveResult: audio.LiveResult, cleanSound: audio.CleanSound,
				muteOutput: audio.MuteOutput, uploadMB: audio.UploadMB, maxMinutes: audio.MaxMinutes,
			}
		}
		if shortcuts := state.Shortcuts; shortcuts != nil {
			host.settingsForm.strictShortcuts, host.settingsForm.returnFinishes = shortcuts.StrictShortcuts, shortcuts.ReturnFinishes
		}
		if experimental := state.Experimental; experimental != nil {
			host.settingsForm.sessionsOn, host.settingsForm.powerSaving = experimental.SessionsOn, experimental.PowerSaving.On
			host.settingsForm.aneModel = experimental.PowerSaving.Choice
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
		host.pageUI.setOpen = true
		host.settingsMeetingUI = meetingSettingsUI{
			mode: settingsLanguageCode(state.CaptureModeSelected, state.CaptureModeOptions), hide: state.HideFromSharing, detect: state.DetectMeetings, auto: state.AutoStart,
			correction: speechContextState{text: state.CorrectionStyle},
		}
	}
	host.settingsDialogUI = settingsDialogLocalUI{
		Open: &host.settingsOpen, Router: host.settingsRouter, Form: &host.settingsForm,
		HistoryAccess: &host.historyAccessUI, Storage: &host.settingsStorageUI, Updates: &host.updatesUI,
		Models: &host.modelsUI, Remote: remoteLocalUI{wait: &host.remoteWaitUI, dialog: &host.remoteDialogUI},
	}
}

func (host *meetingDemoHost) setAppLanguage(languageTag string) {
	host.record("setAppLanguage %s", languageTag)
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
func (host *meetingDemoHost) setCopyResult(on bool)  { host.record("setCopyResult %t", on) }
func (host *meetingDemoHost) setMenuBar(on bool)     { host.record("setMenuBar %t", on) }
func (host *meetingDemoHost) setDock(on bool)        { host.record("setDock %t", on) }
func (host *meetingDemoHost) setCloseToTray(on bool) { host.record("setCloseToTray %t", on) }
func (host *meetingDemoHost) setOpenAtLogin(on bool) { host.record("setOpenAtLogin %t", on) }
func (host *meetingDemoHost) setTheme(theme string)  { host.record("setTheme %s", theme) }
func (host *meetingDemoHost) setSidebarChoice(choice string) {
	host.record("setSidebarChoice %s", choice)
}
func (host *meetingDemoHost) setReduceMotion(on bool) { host.record("setReduceMotion %t", on) }
func (host *meetingDemoHost) setOpening(on bool)      { host.record("setOpening %t", on) }
func (host *meetingDemoHost) setOpeningLength(ms int) { host.record("setOpeningLength %d", ms) }
func (host *meetingDemoHost) setPaletteColor(color string) {
	host.record("setPaletteColor %s", color)
}
func (host *meetingDemoHost) setInterfaceScale(scale float64) {
	host.record("setInterfaceScale %g", scale)
}
func (host *meetingDemoHost) setFont(font string) {
	host.record("setFont %s", font)
}
func (host *meetingDemoHost) setFeatureShown(featureID string, shown bool) {
	host.record("setFeatureShown %s %t", featureID, shown)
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
func (host *meetingDemoHost) setSkipSilence(on bool) { host.record("setSkipSilence %t", on) }
func (host *meetingDemoHost) setCleanSound(on bool)  { host.record("setCleanSound %t", on) }
func (host *meetingDemoHost) setLiveResult(on bool)  { host.record("setLiveResult %t", on) }
func (host *meetingDemoHost) setMuteOutput(on bool)  { host.record("setMuteOutput %t", on) }
func (host *meetingDemoHost) setUploadMB(megabytes float64) {
	host.record("setUploadMB %g", megabytes)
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
func (host *meetingDemoHost) chooseSystemSound(eventID, choice string) {
	host.record("chooseSystemSound %s %s", eventID, choice)
}
func (host *meetingDemoHost) tryCueSound(eventID string) { host.record("tryCueSound %s", eventID) }
func (host *meetingDemoHost) setSoundVolume(volume int)  { host.record("setSoundVolume %d", volume) }

func (host *meetingDemoHost) overlayEdited()           { host.record("overlayEdited") }
func (host *meetingDemoHost) openShortcutPermissions() { host.record("openShortcutPermissions") }
func (host *meetingDemoHost) openShortcutFeature(path string) {
	host.record("openShortcutFeature %s", path)
}
func (host *meetingDemoHost) setStrictShortcuts(on bool) { host.record("setStrictShortcuts %t", on) }

func (host *meetingDemoHost) setReturnFinishes(on bool) { host.record("setReturnFinishes %t", on) }

func (host *meetingDemoHost) setSessionKeys(slot int, keys string) {
	host.record("setSessionKeys %d %s", slot, keys)
}

func (host *meetingDemoHost) setTaskModel(id string)     { host.record("setTaskModel %s", id) }
func (host *meetingDemoHost) setTaskTrigger(trigger int) { host.record("setTaskTrigger %d", trigger) }
func (host *meetingDemoHost) setTaskKeys(keys string)    { host.record("setTaskKeys %s", keys) }
func (host *meetingDemoHost) chooseTasksFolder()         { host.record("chooseTasksFolder") }
func (host *meetingDemoHost) setSGLiveOn(on bool)        { host.record("setSGLiveOn %t", on) }
func (host *meetingDemoHost) setSGLiveModel(code string) { host.record("setSGLiveModel %q", code) }
func (host *meetingDemoHost) retryPictureCheck()         { host.record("retryPictureCheck") }
func (host *meetingDemoHost) allowSGLiveScreen()         { host.record("allowSGLiveScreen") }
func (host *meetingDemoHost) allowSGLiveHearing()        { host.record("allowSGLiveHearing") }
func (host *meetingDemoHost) setSGLiveKeys(keys string)  { host.record("setSGLiveKeys %q", keys) }
func (host *meetingDemoHost) openSGLiveBar()             { host.record("openSGLiveBar") }
func (host *meetingDemoHost) closeSGLive()               { host.record("closeSGLive") }
func (host *meetingDemoHost) setTaskCapsule(on bool)     { host.record("setTaskCapsule %t", on) }
func (host *meetingDemoHost) setTaskBackup(on bool)      { host.record("setTaskBackup %t", on) }
func (host *meetingDemoHost) showTaskBackups(versions bool) {
	host.record("showTaskBackups %t", versions)
}
func (host *meetingDemoHost) setTaskAsk(on bool) { host.record("setTaskAsk %t", on) }

func (host *meetingDemoHost) setTasksOn(on bool)    { host.record("setTasksOn %t", on) }
func (host *meetingDemoHost) answerSGLive(on bool)  { host.record("answerSGLive %t", on) }
func (host *meetingDemoHost) setSessionsOn(on bool) { host.record("setSessionsOn %t", on) }
func (host *meetingDemoHost) setMeetingPowerSaving(on bool) {
	host.record("setMeetingPowerSaving %t", on)
}
func (host *meetingDemoHost) setMeetingPowerSavingLiveOnly(on bool) {
	host.record("setMeetingPowerSavingLiveOnly %t", on)
}
func (host *meetingDemoHost) setMeetingANEModel(id string) {
	host.record("setMeetingANEModel %s", id)
}
func (host *meetingDemoHost) downloadMeetingANE(id string) { host.record("downloadMeetingANE %s", id) }
func (host *meetingDemoHost) cancelMeetingANE(id string)   { host.record("cancelMeetingANE %s", id) }
func (host *meetingDemoHost) retryMeetingANENeeds()        { host.record("retryMeetingANENeeds") }
func (host *meetingDemoHost) deleteMeetingANE(id string)   { host.record("deleteMeetingANE %s", id) }
func (host *meetingDemoHost) setTuning(key string, value float64, on bool, choice string) {
	host.record("setTuning %s %v %t %q", key, value, on, choice)
}
func (host *meetingDemoHost) resetTuning() { host.record("resetTuning") }

func (host *meetingDemoHost) setSendWindow(on bool) { host.record("setSendWindow %t", on) }
func (host *meetingDemoHost) setSendClipboardImage(on bool) {
	host.record("setSendClipboardImage %t", on)
}
func (host *meetingDemoHost) setSendClipboardImageWithSelection(on bool) {
	host.record("setSendClipboardImageWithSelection %t", on)
}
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

func (host *meetingDemoHost) runSelfCheck() { host.record("runSelfCheck") }
func (host *meetingDemoHost) openWhatsNew() { host.record("openWhatsNew") }
func (host *meetingDemoHost) saveBundle()   { host.record("saveBundle") }
func (host *meetingDemoHost) copyDiagnostics(_ aboutServices) {
	host.record("copyDiagnostics")
}
func (host *meetingDemoHost) reportBug(_ aboutServices) { host.record("reportBug") }
func (host *meetingDemoHost) navigate(path string)      { host.record("navigate %s", path) }

func (host *meetingDemoHost) setMeetingCaptureMode(captureMode string) {
	host.record("setMeetingCaptureMode %s", captureMode)
}
func (host *meetingDemoHost) setMeetingPresentation(seconds int) {
	host.record("setMeetingPresentation %d", seconds)
}
func (host *meetingDemoHost) setMeetingAutoStart(auto bool) {
	host.record("setMeetingAutoStart %t", auto)
}

func (host *meetingDemoHost) setMeetingDetect(detect bool) {
	host.record("setMeetingDetect %t", detect)
}

func (host *meetingDemoHost) setMeetingHideFromSharing(hideFromSharing bool) {
	host.record("setMeetingHideFromSharing %t", hideFromSharing)
}
func (host *meetingDemoHost) setMeetingASR(speechModelID string) {
	host.record("setMeetingASR %s", speechModelID)
}
func (host *meetingDemoHost) setMeetingLanguage(languageCode string) {
	host.record("setMeetingLanguage %s", languageCode)
}
func (host *meetingDemoHost) setMeetingSpeakers(on bool) {
	host.record("setMeetingSpeakers %t", on)
}
func (host *meetingDemoHost) setMeetingLLM(languageModelID string) {
	host.record("setMeetingLLM %s", languageModelID)
}
func (host *meetingDemoHost) setMeetingTranslateTarget(languageCode string) {
	host.record("setMeetingTranslateTarget %s", languageCode)
}
func (host *meetingDemoHost) autosaveMeetingCorrectionStyle(changed, focused bool) {
	correction := &host.settingsMeetingUI.correction
	if changed {
		correction.dirty = true
		correction.seq++
		host.record("autosaveMeetingCorrectionStyle %t %t", changed, focused)
	} else if correction.dirty && !focused {
		correction.dirty = false
		host.record("saveMeetingCorrectionStyle")
	}
}
func (host *meetingDemoHost) resetMeetingCorrectionStyle() {
	host.settingsMeetingUI.correction.dirty = false
	host.record("resetMeetingCorrectionStyle")
}

func (host *meetingDemoHost) answerShortcutPrompt() { host.record("answerShortcutPrompt") }
func (host *meetingDemoHost) openShortcutPromptLink(_ shortcutPromptServices, link string) {
	host.record("openShortcutPromptLink %s", link)
}
func (host *meetingDemoHost) changeShortcutPrompt(path string) {
	host.record("changeShortcutPrompt %s", path)
}

func (host *meetingDemoHost) setMeetingLiveSpeakers(enabled bool) {
	host.record("setMeetingLiveSpeakers %t", enabled)
}

func (host *meetingDemoHost) setVoiceMatching(enabled bool) {
	host.record("setVoiceMatching %t", enabled)
}
