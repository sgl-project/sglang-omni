package main

type settingsGeneralActions interface {
	setAppLanguage(languageTag string)
	setMainLanguage(languageCode string)
	addOtherLanguage(languageCode string)
	removeOtherLanguage(languageCode string)
	setCopyResult(on bool)
	setMenuBar(on bool)
	setDock(on bool)
	setCloseToTray(on bool)
	setOpenAtLogin(on bool)
	setFeatureShown(featureID string, shown bool)
	openOnboarding()
}

type settingsAppearanceActions interface {
	setTheme(theme string)
	setInterfaceScale(scale float64)
	setFont(font string)
	setSidebarChoice(choice string)
	setReduceMotion(on bool)
	setOpening(on bool)
	setOpeningLength(ms int)
	setPaletteColor(color string) // "#0d9384"
}

type settingsPrivacyActions interface {
	historyAccessActions
	setSendWindow(on bool)
	setSendClipboardImage(on bool)
	setSendClipboardImageWithSelection(on bool)
	setKeepHistory(on bool)
	setKeepAudio(on bool)
	showHistorySettings()
	clearHistory()
	setLogText(on bool)
}

type settingsMeetingActions interface {
	setMeetingCaptureMode(captureMode string)
	setMeetingHideFromSharing(hideFromSharing bool)
	setMeetingDetect(detect bool)
	setMeetingAutoStart(auto bool)
	setMeetingLiveSpeakers(enabled bool)
	setVoiceMatching(enabled bool)
	setMeetingASR(speechModelID string)
	setMeetingLanguage(languageCode string)
	setMeetingSpeakers(on bool)
	setMeetingLLM(languageModelID string)
	setMeetingTranslateTarget(languageCode string)
	setMeetingPresentation(seconds int)
	autosaveMeetingCorrectionStyle(changed, focused bool)
	resetMeetingCorrectionStyle()
}

type settingsStorageActions interface {
	openStorageFolder(directory string)
	chooseStorageDataFolder()
	chooseStorageModelFolder()
	showHistorySettings()
	removePrevious()
	dismissMoveFailure()
	cancelStorageDataMove()
	cancelStorageModelMove()
	resetLook()
	resetSettings()
	askErase()
	eraseAll()
	exportLibrary(withKeys bool)
	importLibrary(withKeys bool)
	setStorageModelBackup(on bool)
}

type settingsOverlayActions interface {
	overlayEdited()
}

type shortcutPresetActions interface {
	applyShortcutPreset(preset string)
}

type settingsShortcutsActions interface {
	shortcutPresetActions
	keyRecorderActions
	openShortcutPermissions()
	openShortcutFeature(path string)
	setStrictShortcuts(on bool)
	setReturnFinishes(on bool)
}

type settingsTasksActions interface {
	keyRecorderActions
	setTaskKeys(keys string)
	setTaskTrigger(trigger int)
	setTaskModel(id string)
	chooseTasksFolder()
	setTaskAsk(on bool)
	setTaskCapsule(on bool)
	setTaskBackup(on bool)
	showTaskBackups(versions bool)
}

type settingsSGLiveActions interface {
	keyRecorderActions
	privacyActions
	openShortcutFeature(path string)
	setSGLiveOn(on bool)
	setSGLiveModel(code string)
	retryPictureCheck()
	allowSGLiveScreen()
	allowSGLiveHearing()
	setSGLiveKeys(keys string)
	openSGLiveBar()
	closeSGLive()
}

type settingsExperimentalActions interface {
	keyRecorderActions
	tuningActions
	openShortcutFeature(path string)
	setSessionKeys(slot int, keys string)
	setSessionsOn(on bool)
	setTasksOn(on bool)
	privacyActions
	powerSavingActions
}

// powerSavingActions: Power-saving meeting mode's row (meeting_ane.go).
type powerSavingActions interface {
	setMeetingPowerSaving(on bool)
	setMeetingPowerSavingLiveOnly(on bool)
	setMeetingANEModel(id string)
	downloadMeetingANE(id string)
	retryMeetingANENeeds()
	cancelMeetingANE(id string)
	deleteMeetingANE(id string)
}

type keyRecorderActions interface {
	beginHotkeyRecord(row *keyRow, save func(keys string)) string
	saveShortcutRecorderKeys(keys string, row *keyRow, save func(keys string)) string
	typeShortcutKeys(row *keyRow) customKeysViewState
	saveTypedShortcutKeys(row *keyRow, save func(keys string)) customKeysViewState
	cancelHotkeyRecord()
	openShortcutPermissions()
	markShortcutRecorderFocused()
}

type shortcutPromptActions interface {
	answerShortcutPrompt()
	openShortcutPromptLink(services shortcutPromptServices, link string)
	changeShortcutPrompt(path string)
}

type settingsAudioActions interface {
	settingsSoundsActions
	loadDevices()
	restartHelper()
	addDevice(deviceID string)
	moveDevice(deviceID string, delta int)
	removeDevice(deviceID string)
	setSkipSilence(on bool)
	setCleanSound(on bool)
	setLiveResult(on bool)
	setUploadMB(megabytes float64)
	setMaxMinutes(minutes float64)
	setMuteOutput(on bool)
}

type settingsSoundsActions interface {
	chooseSoundSource(sourceID string)
	chooseSoundPair(start, stop string)
	previewSoundPair(start, stop string)
	stopPreview()
	chooseSystemSound(eventID, choice string)
	tryCueSound(eventID string)
	setSoundVolume(volume int)
}
