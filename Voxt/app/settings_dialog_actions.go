package main

type settingsDialogActions interface {
	settingsGeneralActions
	modelsActions
	remoteActions
	onboardingActions
	permissionsActions
	settingsAudioActions
	settingsOverlayActions
	settingsShortcutsActions
	settingsExperimentalActions
	settingsTasksActions
	settingsSGLiveActions
	settingsAppearanceActions
	settingsPrivacyActions
	settingsStorageActions
	settingsAboutActions
	updatesActions
	navigate(path string)
	answerSGLive(on bool)
}
