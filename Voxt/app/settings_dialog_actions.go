package main

type settingsDialogActions interface {
	settingsGeneralActions
	settingsTasksActions
	modelsActions
	remoteActions
	onboardingActions
	permissionsActions
	settingsAudioActions
	settingsOverlayActions
	settingsShortcutsActions
	featureActions
	notesActions
	settingsMeetingActions
	settingsSGLiveActions
	settingsAppearanceActions
	settingsPrivacyActions
	settingsStorageActions
	settingsAboutActions
	updatesActions
	navigate(path string)
}
