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
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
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
	settingsSaved    <-chan struct{} // closed when the last edit has been written (saveInOrder)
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

	scaleSave         chan struct{} // tail of the current queue
	pendingScaleSaves int           // includes saves still publishing after a reset
}

// settingsDialogCacheKey is every input of the settings dialog's own
// view state (settings_dialog_view_state.go): open, the two paths and the
// language. The sections' models have their own caches.
type settingsDialogCacheKey struct {
	hidden          string
	open            bool
	path, shownPath string
	locale          string
	search          string
}

// updateSettings changes the settings: at once in the snapshot, and in
// the service (saved in the background, then announced with Changed).
// fn must only set fields, as it runs on both. No two shortcuts keep the
// same keys (hotkey.Settle).
func (a *app) updateSettings(change func(*settings.Settings)) {
	a.saveInOrder(a.savingSettings(change))
}

// saveInOrder runs save in the background after the saves before it. Two
// edits of one setting must not be written the other way round: the older
// value would stay saved, and its Changed would put it back on screen.
func (a *app) saveInOrder(save func()) {
	before, done := a.settingsSaved, make(chan struct{})
	a.settingsSaved = done
	a.async(func() {
		if before != nil {
			<-before
		}
		save()
		close(done)
	})
}

// savingSettings applies the edit now and returns the work to do off the UI thread.
func (a *app) savingSettings(change func(*settings.Settings)) func() {
	fn := func(s *settings.Settings) {
		change(s)
		hotkey.Settle(&s.Features)
	}
	a.settingsRevision++
	a.featureRevision++
	fn(&a.prefs)
	resolveTasks(&a.prefs)
	st := a.settings
	return func() {
		if err := st.Update(context.Background(), fn); err != nil {
			a.post(func() { a.toast(i18n.T("Could not save the settings: %v", err)) })
		}
	}
}

// settingsChanged applies saved settings to the app.
func (a *app) settingsChanged(old, new settings.Settings) {
	if a.pendingScaleSaves > 0 && old.Appearance.Scale != new.Appearance.Scale {
		// A size-only notification can carry an entire pre-reset snapshot.
		// The size and picker were already updated by the action.
		before := old
		before.Appearance.Scale = new.Appearance.Scale
		if reflect.DeepEqual(before, new) {
			a.overlayStyleChanged()
			return
		}
	}
	hotkey.Settle(&new.Features) // the file may have been written by hand
	a.settingsRevision++
	a.featureRevision++
	if old.Appearance.Palette != new.Appearance.Palette {
		before := old
		before.Appearance.Palette = new.Appearance.Palette
		if reflect.DeepEqual(before, new) {
			// A preview save can arrive after other settings were edited.
			// Apply only the fields it owns to the live settings.
			palette := a.prefs.Appearance.Palette
			a.syncSavedPalette(&a.prefs.Appearance)
			if a.prefs.Appearance.Palette != palette {
				a.invalidatePaletteOverlays()
			}
			return
		}
	}
	if a.paletteSavePending {
		// An earlier background save can publish after a newer accent.
		new.Appearance.Palette = a.prefs.Appearance.Palette
	}
	if a.pendingScaleSaves > 0 {
		new.Appearance.Scale = a.prefs.Appearance.Scale
	}
	// The live detail width moves only on the main thread (a drag save or
	// a reset); a notification published before a reset must not restore it.
	new.Appearance.HistoryDetailWidth = a.prefs.Appearance.HistoryDetailWidth
	new.Panel = a.prefs.Panel               // as the width: a drag or a reset on the main thread
	new.Overlay.Dark = a.prefs.Overlay.Dark // resolved, not stored: resolveOverlayFace compares
	resolveTasks(&new)                      // tasks_platform.go
	a.prefs = new
	a.resolveOverlayFace()
	a.familySettingsChanged(old, new) // family.go: the shared settings, the manifest
	if (old.Dictionary.Learn && !new.Dictionary.Learn) || (old.Dictionary.Enabled && !new.Dictionary.Enabled) {
		a.learner.Stop() // learn_link.go: nothing read from now on, nothing proposed
	}
	if old.General.Language != new.General.Language {
		a.applyLocale()
	}
	if old.Features.TasksOn != new.Features.TasksOn || !slices.Equal(old.Features.Hidden, new.Features.Hidden) {
		a.buildMenu() // the menus follow the hidden features
		a.leaveHiddenPage()
	}
	if old.General.MenuBar != new.General.MenuBar {
		a.applyTray() // tray.go
	}
	if old.General.HideDock != new.General.HideDock {
		a.applyDock() // tray.go
	}
	if old.General.KeepOnTop != new.General.KeepOnTop {
		if a.win != nil {
			a.win.SetAlwaysOnTop(new.General.KeepOnTop)
		}
		a.buildMenu() // its check mark
	}
	if old.Privacy.KeepHistory != new.Privacy.KeepHistory {
		a.loadTrayRecent() // the Reopen card list exists only with history on
		a.keepSessions()   // history off: the saved sessions go at once
		a.persistAskDraft()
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
	a.sgliveSettingsChanged(old, new) // settings_sglive_controller.go
	if !reflect.DeepEqual(old.Features, new.Features) {
		a.syncHotkeys()          // session_hotkeys.go
		a.buildTrayMenu()        // the shortcuts it shows
		a.meetingDetectChanged() // meeting_detect.go: Detect meetings, the hidden Meetings
	}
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
	if old.Overlay != new.Overlay || old.Appearance.Scale != new.Appearance.Scale {
		a.overlayStyleChanged()
	}
	if old.Appearance.Palette != new.Appearance.Palette || old.Appearance.CardTint != new.Appearance.CardTint {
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
	if old.Models.KeepResident != new.Models.KeepResident {
		a.applyKeepResident(new.Models)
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
	f.theme, f.scale, f.font, f.reduceMotion = appearance.Theme, appearance.Scale, appearance.Font, appearance.ReduceMotion
	f.sidebar = appearance.Sidebar
	f.sessionsOn = s.Features.SessionsOn
	f.keepHistory, f.keepAudio, f.logText = s.Privacy.KeepHistory, s.Privacy.KeepAudio, s.Privacy.LogText
	a.histAccessUI.historyAccess = s.Privacy.HistoryAccess
	f.muteOutput = s.Audio.MuteOn()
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
	case "/tasks":
		a.checkTaskComputer(false)
	case "/models":
		a.modelsShown() // models_memory.go
	case "/appearance":
		a.colorEditorOpen, a.cardEditorOpen = false, false
	case "/permissions":
		a.recheckPermissions() // permissions.go
		a.watchAccessibility()
	case "/audio":
		a.loadDevices()         // settings_audio_controller.go
		a.prepareSoundChoices() // settings_soundchoice_controller.go
	case "/general":
		// A service listed on a task card may have exited on its own.
		for _, item := range a.tasks.items {
			if s := item.services; s != nil && !s.checking {
				a.checkTaskServices(item.id, nil)
			}
		}
	case "/transcribe", "/translate", "/rewrite", "/meetings", "/how-it-works":
		a.loadGlossaryTerms() // its count, and the instructions
	case "/app-enhancement":
		a.aeShown() // appenhance_controller.go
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

func (a *app) settingsModelsViewState() *settingsModelsViewState {
	state := &settingsModelsViewState{
		Models: a.modelsPageModel(), BackBar: a.onboardingBackViewState(a.shownPath()),
		RemoteCards: a.remoteCardsModel(local.ASR), Services: a.remoteCardsModel(local.LLM),
	}
	state.Fallback = a.fallbackModel()
	return state
}

func (a *app) settingsDialogModel(now time.Time) settingsDialogViewState {
	currentPath := a.setRouter.Path()
	featurePath := ""
	if !a.settingsOpen {
		if id, ok := featurePageSection(a.router.Path()); ok {
			featurePath = id
			currentPath = "/" + id
		}
	}
	open := a.settingsOpen || featurePath != ""
	search := a.settingsForm.search
	if featurePath != "" {
		search = ""
	}
	key := settingsDialogCacheKey{hidden: strings.Join(a.prefs.Features.Hidden, " "), open: open, path: currentPath, shownPath: a.shownPath(), locale: i18n.Locale(), search: search}
	if !a.dialogCache.valid || a.dialogCache.key != key {
		a.dialogCache.state = buildSettingsDialogViewState(settingsSections(a.prefs.Features), key.open, key.path, key.shownPath)
		a.dialogCache.key, a.dialogCache.valid = key, true
	}
	state := a.dialogCache.state
	if !state.Open {
		return state
	}
	current := strings.TrimPrefix(state.Path, "/")
	if strings.TrimSpace(search) != "" {
		state.SearchSectionStates = map[string]settingsDialogSearchSectionState{}
		for _, section := range state.Sections {
			if section.ID == current {
				continue
			}
			a.settingsDialogSectionModel(&state, section.ID, now)
			switch section.ID {
			case "transcribe", "translate", "rewrite":
				state.SearchSectionStates[section.ID] = settingsDialogSearchSectionState{Feature: state.Feature, Choice: state.Choice, Test: state.Test}
			case "meetings":
				state.SearchSectionStates[section.ID] = settingsDialogSearchSectionState{Choice: state.Choice}
			}
		}
	}
	a.settingsDialogSectionModel(&state, current, now)
	return state
}

// settingsDialogLocal is the interface-local state shared by Settings and
// top-level feature pages. The section models are the same in both places.
func (a *app) settingsDialogLocal() settingsDialogLocalUI {
	local := settingsDialogLocalUI{
		Router: a.setRouter, Form: &a.settingsForm,
		HistoryAccess: &a.histAccessUI, Storage: &a.storageState.settingsStorageLocalUI,
		Updates: &a.updUI, Models: &a.modelsLocalUI,
		Remote:  remoteLocalUI{dialog: &a.provDlg.providerDialogLocalUI},
		Feature: a.fui, Meeting: a.meetingUI,
		Lab: &a.lab.ui, AppRules: &a.aeUI,
	}
	if a.lab.test != nil {
		local.Test = &a.lab.test.llmDebugUI
	}
	return local
}

// showFeaturePage draws a feature's ordinary top-level page using its
// existing Settings section content.
func (a *app) showFeaturePage(c *uiContext) {
	featureSettingsPage(c, a.settingsDialogModel(a.now()), a, a.settingsDialogLocal())
}

// settingsDialogSectionModel builds one section's state. Global search calls it
// for the other sections first, so their controls are available to search.
func (a *app) settingsDialogSectionModel(state *settingsDialogViewState, id string, now time.Time) {
	switch id {
	case "general", "languages":
		section := a.generalSettingsModel()
		state.General = &section
	case "models", "language-models":
		state.Models = a.settingsModelsViewState()
		if id == "language-models" && a.router.Path() == tasksPath {
			state.Models.TaskModelHint = i18n.T("Task models must support the OpenAI Chat Completions API, streaming and tool calls.")
		}
	case "transcribe", "translate", "rewrite":
		section := a.featurePageModel(id)
		choice := a.featureModelChoice(id)
		state.Feature, state.Choice = &section, &choice
		state.Lab, state.Test = a.labModel(), a.labTestModel(id)
	case "meetings":
		section := a.meetingSettingsModel()
		choice := meetingModelChoice(section)
		state.Meeting, state.Choice = &section, &choice
		state.Lab, state.Test = a.labModel(), a.labTestModel(labMeetingPart(&a.lab.ui))
	case labTasks:
		section := a.tasksSettingsModel()
		state.Tasks, state.Lab = &section, a.labModel()
	case "how-it-works":
		state.Lab = a.labModel()
	case "app-enhancement":
		section := a.appEnhancementModel()
		state.AppRules = &section
	case "experiments":
		section := a.experimentalSettingsModel()
		state.Experiments = &section
	case "permissions":
		section := a.permissionsModel()
		state.Permissions = &section
	case "audio":
		section := a.audioSettingsModel(now)
		state.Audio = &section
	case "shortcuts":
		section := a.shortcutsSettingsModel()
		state.Shortcuts = &section
	case "sglive":
		section := a.sgliveSettingsModel()
		state.SGLive = &section
	case "appearance":
		section := a.appearanceSettingsModel()
		state.Appearance = &section
		overlay := a.overlaySettingsModel()
		state.Overlay = &overlay
	case "privacy":
		section := a.privacySettingsModel(now)
		state.Privacy = &section
	case "storage":
		section := a.storageSettingsModel()
		state.Storage = &section
		privacy := a.privacySettingsModel(now)
		state.Privacy = &privacy
	case "about":
		section := a.aboutSettingsModel()
		state.About = &section
		updates := a.updatesSettingsModel(now)
		state.Updates = &updates
	}
}
