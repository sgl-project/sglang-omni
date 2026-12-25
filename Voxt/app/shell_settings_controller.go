package main

// Settings controller: the settings service seen from the UI (a snapshot
// in a.prefs, kept by settings.Changed), and the language and theme it drives.

import (
	"context"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// settingsState is the settings dialog's sections' view state, embedded
// in app: each section keeps its own struct in its file.
type settingsState struct {
	storageState // settings_storage_controller.go
	aboutState   // settings_about_controller.go
	settingsForm // shell_settings.go: the controls that edit a setting

	settingsRevision uint64
	generalCache     struct {
		key   generalSettingsCacheKey
		state settingsGeneralViewState
		valid bool
	}
	dialogCache struct {
		key   settingsDialogCacheKey
		state settingsDialogViewState
		valid bool
	}
}

// settingsDialogCacheKey is every input of the settings dialog's own
// view state (settings_dialog_view_state.go): open, the two paths and the
// language. The sections' models have their own caches.
type settingsDialogCacheKey struct {
	tasksOn, sglive bool
	open            bool
	path, shownPath string
	locale          string
}

// updateSettings changes the settings: at once in the snapshot, and in
// the service (saved in the background, then announced with Changed).
// fn must only set fields, as it runs on both.
func (a *app) updateSettings(fn func(*settings.Settings)) {
	a.settingsRevision++
	a.featureRevision++
	fn(&a.prefs)
	st := a.settings
	a.async(func() {
		if err := st.Update(context.Background(), fn); err != nil {
			a.post(func() { a.toast(i18n.T("Could not save the settings: %v", err)) })
		}
	})
}

// settingsChanged applies saved settings to the app.
func (a *app) settingsChanged(old, new settings.Settings) {
	a.settingsRevision++
	a.featureRevision++
	if old.Appearance.Palette != new.Appearance.Palette || old.Appearance.WindowTransparency != new.Appearance.WindowTransparency {
		before := old
		before.Appearance.Palette = new.Appearance.Palette
		before.Appearance.WindowTransparency = new.Appearance.WindowTransparency
		if reflect.DeepEqual(before, new) {
			// A preview save can arrive after other settings were edited.
			// Apply only the fields it owns to the live settings.
			palette := a.prefs.Appearance.Palette
			a.syncSavedAppearancePreview(&a.prefs.Appearance)
			a.loadAppearancePreview()
			if a.prefs.Appearance.Palette != palette {
				a.invalidatePaletteOverlays()
			}
			return
		}
	}
	if ap := a.prefs.Appearance; ap.Palette != new.Appearance.Palette || ap.WindowTransparency != new.Appearance.WindowTransparency {
		// An earlier background save can publish after a newer appearance edit.
		a.syncSavedAppearancePreview(&new.Appearance)
	}
	// The live detail width moves only on the main thread (a drag save or
	// a reset); a notification published before a reset must not restore it.
	new.Appearance.HistoryDetailWidth = a.prefs.Appearance.HistoryDetailWidth
	new.Overlay.Dark = a.prefs.Overlay.Dark // resolved, not stored: resolveOverlayFace compares
	a.prefs = new
	a.resolveOverlayFace()
	a.familySettingsChanged(old, new) // family.go: the shared settings, the manifest
	if (old.Dictionary.AutoAdd && !new.Dictionary.AutoAdd) || (old.Dictionary.Learn && !new.Dictionary.Learn) || (old.Dictionary.Enabled && !new.Dictionary.Enabled) {
		a.learner.Stop() // learn_link.go: nothing read from now on, nothing proposed
	}
	if old.General.Language != new.General.Language {
		a.applyLocale()
	}
	if old.Features.TasksOn != new.Features.TasksOn || !slices.Equal(old.Features.Hidden, new.Features.Hidden) {
		a.buildMenu() // the menus follow the hidden features
	}
	if old.General.MenuBar != new.General.MenuBar {
		a.applyTray() // tray.go
	}
	if old.General.HideDock != new.General.HideDock {
		a.applyDock() // tray.go
	}
	if old.Privacy.KeepHistory != new.Privacy.KeepHistory {
		a.loadTrayRecent() // the Reopen card list exists only with history on
		a.keepSessions()   // history off: the saved sessions go at once
		a.overlaySync()
		if !new.Privacy.KeepHistory {
			a.clearTaskResults()
			a.forgetTasks() // tasks_forget.go
			a.saveTasks()
		}
	}
	if old.Updates.BetaOn(a.version) != new.Updates.BetaOn(a.version) {
		a.applyBeta() // updates.go
	}
	if !reflect.DeepEqual(old.AppEnhancement, new.AppEnhancement) {
		a.syncTrees() // appenhance.go
	}
	if !reflect.DeepEqual(old.Features, new.Features) {
		a.syncHotkeys()          // session_hotkeys.go
		a.buildTrayMenu()        // the shortcuts it shows
		a.meetingDetectChanged() // meeting_detect.go: Detect meetings, the hidden Meetings
	}
	a.sgliveSettingsChanged(old, new) // settings_sglive_controller.go
	if !slices.Equal(old.Audio.Devices, new.Audio.Devices) {
		a.buildTrayMenu() // the microphone it checks
	}
	if old.General.LaunchAtLogin != new.General.LaunchAtLogin && new.General.LaunchAtLogin != a.loginIs && a.hasMenu {
		on := new.General.LaunchAtLogin
		go func() {
			err := mygo.App.SetOpenAtLogin(on)
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not change “Open at login”: %v", err))
					return
				}
				a.loginIs = on
			})
		}()
	}
	if old.Overlay != new.Overlay {
		a.overlayStyleChanged()
	}
	if old.Appearance.Palette != new.Appearance.Palette {
		a.invalidatePaletteOverlays()
	}
	if old.Appearance.Font != new.Appearance.Font {
		a.fontChanged()
	}
	if old.Features.Transcribe.ASR != new.Features.Transcribe.ASR {
		a.warmSpeech() // models_omni.go: the new model loads before its first session
	}
	if old.Models.KeepLoaded != new.Models.KeepLoaded {
		a.applyKeepLoaded(new.Models) // models_keep.go
	}
	if !reflect.DeepEqual(old.Providers, new.Providers) || old.Network != new.Network {
		a.readUnreadKeys() // remote_link.go: a setup that came over
		a.syncRemote()
	}
	a.historySettingsChanged(old, new) // history_settings_ops.go
	a.syncHistoryAccess()              // history_access.go
	a.loadSettingsForm()
}

// loadSettingsForm sets the controls from a.prefs.
func (a *app) loadSettingsForm() {
	s := a.prefs
	f := &a.settingsForm
	general := a.generalSettingsModel()
	f.language, f.mainLanguage = general.Language, general.MainLanguage
	f.menuBar, f.closeToTray, f.openAtLogin = general.MenuBar, general.CloseToTray, general.OpenAtLogin
	f.dock, f.copyResult = general.Dock, general.CopyResult
	appearance := a.appearanceSettingsModel()
	f.theme, f.scale, f.font, f.reduceMotion, f.sidebar = appearance.Theme, appearance.Scale, appearance.Font, appearance.ReduceMotion, appearance.Sidebar
	f.opening, f.openingSpeed = appearance.Opening, float64(appearance.OpeningLength)
	a.loadAppearancePreview() // settings_appearance_controller.go
	f.strictShortcuts, f.returnFinishes = s.Features.StrictShortcuts, s.Features.ReturnFinishes
	f.sessionsOn, f.powerSaving = s.Features.SessionsOn, s.Features.Meeting.PowerSaving
	f.aneModel = aneModelIndex(s.Features.Meeting)
	f.liveOnly = s.Features.Meeting.PowerSavingLiveOnly
	f.keepHistory, f.keepAudio, f.logText = s.Privacy.KeepHistory, s.Privacy.KeepAudio, s.Privacy.LogText
	f.sendWindow, f.sendClipboard = s.Privacy.SendWindow, s.Privacy.SendClipboardImage
	f.sendClipboardWithSelection = s.Privacy.SendClipboardImageWithSelection
	a.histAccessUI.historyAccess, a.histAccessUI.historySelection = s.Privacy.HistoryAccess, s.Privacy.HistorySelection
	f.skipSilence = !s.Audio.VAD.Off
	f.liveResult = s.Audio.LiveResult
	f.cleanSound = !s.Audio.Clean.Off
	f.muteOutput = s.Audio.MuteOn()
	f.uploadMB, f.maxMinutes = float64(s.Audio.UploadMB), float64(s.Audio.MaxSeconds)/60
	a.loadOverlayForm() // settings_overlay_controller.go
}

// syncOpenAtLogin reads whether macOS opens VoxtNew at login (the user
// may have turned it off in System Settings) and makes the setting say
// so; it runs when the window opens.
func (a *app) syncOpenAtLogin() {
	go func() {
		on := mygo.App.OpenAtLogin()
		a.post(func() {
			a.loginIs = on
			if on != a.prefs.General.LaunchAtLogin {
				a.updateSettings(func(s *settings.Settings) { s.General.LaunchAtLogin = on })
			}
		})
	}()
}

// openSettings shows the settings dialog at a section's path ("/audio").
func (a *app) openSettings(sub string) {
	if a.setRouter.Path() != sub || !a.settingsOpen {
		a.settingsShown(sub)
	}
	if a.setRouter.Path() != sub {
		a.setRouter.Replace(sub)
	}
	a.settingsOpen = true
}

// settingsShown runs when the settings dialog goes to a section: sections
// that read something when they show start it here.
func (a *app) settingsShown(sub string) {
	switch sub {
	case "/models":
		a.modelsShown() // models_memory.go
	case "/appearance":
		a.colorEditorOpen = false
	case "/permissions":
		a.recheckPermissions() // permissions.go
	case "/sglive":
		a.recheckPermissions() // SGLive's problem may be one of them
	case "/audio":
		a.loadDevices()         // settings_audio_controller.go
		a.prepareSoundChoices() // settings_soundchoice_controller.go
	case "/experimental":
		// A service listed on a task card may have exited on its own.
		for _, item := range a.tasks.items {
			if s := item.services; s != nil && !s.checking {
				a.checkTaskServices(item.id, nil)
			}
		}
	case "/storage":
		a.loadStorage() // settings_storage_controller.go
	case "/about":
		a.loadSysInfo() // sysinfo.go
		a.loadUpdates()
	}
}

// shownPath is the path of what shows: the settings dialog's section
// ("/settings/audio") while it is open, else the page's.
func (a *app) shownPath() string {
	if a.settingsOpen {
		return "/settings" + a.setRouter.Path()
	}
	return a.router.Path()
}

func (a *app) settingsDialogModel(now time.Time) settingsDialogViewState {
	key := settingsDialogCacheKey{tasksOn: a.prefs.Features.TasksOn, sglive: sgliveShipped(), open: a.settingsOpen, path: a.setRouter.Path(), shownPath: a.shownPath(), locale: i18n.Locale()}
	if !a.dialogCache.valid || a.dialogCache.key != key {
		a.dialogCache.state = buildSettingsDialogViewState(settingsSections(key.tasksOn, key.sglive), key.open, key.path, key.shownPath)
		a.dialogCache.key, a.dialogCache.valid = key, true
	}
	state := a.dialogCache.state
	if !state.Open {
		a.tasks.askSGLive = false // closing Settings leaves tasks off
		return state
	}
	if a.tasks.askSGLive {
		state.SGLiveAsk = sgliveNotice(i18n.CurrentTranslator())
	}
	switch strings.TrimPrefix(state.Path, "/") {
	case "general":
		a.lastSettings = "general"
		section := a.generalSettingsModel()
		state.General = &section
	case "models":
		a.lastSettings = "models"
		state.Models = &settingsModelsViewState{
			Models: a.modelsPageModel(), BackBar: a.onboardingBackViewState(modelsPath), RemoteCards: a.remoteCardsModel(local.ASR),
		}
	case "language-models":
		a.lastSettings = "language-models"
		section := a.remotePageModel()
		if a.router.Path() == tasksPath {
			section.TaskModelHint = i18n.T("Task models must support the OpenAI Chat Completions API, streaming and tool calls.")
		}
		state.Remote = &section
	case "permissions":
		a.lastSettings = "permissions"
		section := a.permissionsModel()
		state.Permissions = &section
	case "audio":
		a.lastSettings = "audio"
		section := a.audioSettingsModel(now)
		state.Audio = &section
	case "shortcuts":
		a.lastSettings = "shortcuts"
		section := a.shortcutsSettingsModel()
		state.Shortcuts = &section
	case "tasks":
		a.lastSettings = "tasks"
		section := a.tasksSettingsModel()
		state.Tasks = &section
	case "sglive":
		a.lastSettings = "sglive"
		section := a.sgliveSettingsModel()
		state.SGLive = &section
	case "appearance":
		a.lastSettings = "appearance"
		section := a.appearanceSettingsModel()
		state.Appearance = &section
		overlay := a.overlaySettingsModel()
		state.Overlay = &overlay
	case "privacy":
		a.lastSettings = "privacy"
		section := a.privacySettingsModel(now)
		state.Privacy = &section
	case "storage":
		a.lastSettings = "storage"
		section := a.storageSettingsModel()
		state.Storage = &section
	case "experimental":
		a.lastSettings = "experimental"
		section := a.experimentalSettingsModel()
		state.Experimental = &section
	case "about":
		a.lastSettings = "about"
		section := a.aboutSettingsModel()
		state.About = &section
		updates := a.updatesSettingsModel(now)
		state.Updates = &updates
	}
	return state
}
