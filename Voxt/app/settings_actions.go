package main

type settingsGeneralActions interface {
	setAppLanguage(languageTag string)
	setMainLanguage(languageCode string)
	setChineseScript(script string)
	addOtherLanguage(languageCode string)
	removeOtherLanguage(languageCode string)
	setMenuBar(on bool)
	setDock(on bool)
	setOpenAtLogin(on bool)
	openOnboarding()
	saveBundle()
}

type settingsAppearanceActions interface {
	setTheme(theme string)
	setInterfaceScale(scale float64)
	setFont(font string)
	setReduceMotion(on bool)
	setSidebarVisible(path string, show bool)
	setNotesOn(on bool)
	setMeetingsOn(on bool)
	setFeatureOn(id string, on bool)
	setTasksFeatureOn(on bool)
	setSGLiveOn(on bool)
	setCardTint(color string)
	setPaletteColor(color string) // "#0d9384"
}

type settingsPrivacyActions interface {
	historyAccessActions
	setKeepHistory(on bool)
	setKeepAudio(on bool)
	setHistoryKeep(days int)
	clearHistory()
	setLogText(on bool)
}

type settingsMeetingActions interface {
	keyActions
	setMeetingHideFromSharing(hideFromSharing bool)
	setMeetingDetect(detect bool)
	setMeetingAutoStart(auto bool)
	setCaptionOffer(on bool)
	setMeetingASR(speechModelID string)
	setMeetingLanguage(code string)
	setMeetingSpeakers(when string)
	downloadMeetingSpeakerModel()
	setMeetingLLM(languageModelID string)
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
	setProxyMode(mode int)
	setDownloadSource(source int)
}

type settingsOverlayActions interface {
	overlayEdited()
}

type shortcutPresetActions interface {
	applyShortcutPreset(preset string)
}

type settingsShortcutsActions interface {
	shortcutPresetActions
	keyActions
	setShortcutTrigger(id string, trigger int)
	removeShortcut(id string)
	openShortcutPermissions()
}

type settingsTasksActions interface {
	keyActions
	setTasksFeatureOn(on bool)
	setTaskModel(id string)
	chooseTasksFolder()
	setTaskAccount(chrome bool)
	setTaskRememberMail(on bool)
	setTaskComputer(on bool)
	showTaskComputerHelper()
	checkTaskComputer(bool)
	openPrivacy(services permissionServices, url string)
	setTaskPermission(mode string)
	revokeTaskPermissions()
	setTaskCapsule(on bool)
	setTaskBackup(on bool)
	showTaskBackups(versions bool)
}

type settingsSGLiveActions interface {
	keyActions
	privacyActions
	navigate(path string)
	setSGLiveOn(on bool)
	setSGLiveModel(code string)
	setSGLiveSteps(steps int)
	setSGLiveApproveAll(on bool)
	setSGLiveLargeBar(on bool)
	setSGLivePolish(on bool)
	retryPictureCheck()
	allowSGLiveScreen()
	allowSGLiveHearing()
	openSGLiveBar()
	closeSGLive()
}

type settingsExperimentalActions interface {
	navigate(path string)
	setSessionsOn(on bool)
	privacyActions
}

// keyActions are a key button's (key_recorder.go).
type keyActions interface {
	recordKeys(id string)
	stopKeys()
	pressKeys(keys string, known bool)
	keysShown() // its button is in this frame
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
	chooseDevice(deviceID string) // "" is the system's own
	addDevice(deviceID string)
	moveDevice(deviceID string, delta int)
	removeDevice(deviceID string)
	setMaxMinutes(minutes float64)
	setMuteOutput(on bool)
	setVoiceprintEnabled(on bool)
	setVoiceprintThreshold(threshold float64)
	enrollVoiceprintSample()
	testVoiceprint()
	clearVoiceprint()
}

type settingsSoundsActions interface {
	chooseSoundSource(sourceID string)
	chooseSoundPair(start, stop string)
	previewSoundPair(start, stop string)
	stopPreview()
	setSoundVolume(volume int)
}
