package main

import (
	"time"

	"github.com/egoist/mygo"
)

// app is VoxtNew's UI state: the view state of every page, and handles
// to the domain (the library, the helper). Every field is read and
// written on the main thread: work on other goroutines reaches it through
// post.
//
// Each area keeps its fields in a struct of its own, embedded here, in the
// file of its area (docs/architecture.md):
//
//	shellState        shell.go        window chrome, navigation, notifications, logs
//	settingsState     shell_settings.go  the settings dialog's sections
//	helperLink        helperlink.go   the Swift helper's supervisor and status
//	trayState         tray.go         the menu bar icon
//	permissionsState  permissions.go  Settings → Permissions
//	familyState       family.go       the ActNow family (internal/actnow): the other apps, shared settings
//	modelsState       models_controller.go  the Speech models page, the local models (internal/local)
//	memoryState       models_memory.go  the loaded models' memory (the Speech models page)
//	omniState         models_omni.go  the speech models' runtime (internal/omni)
//	remoteState       remote_link.go  the remote language models, the Language models page
//	sessionState      session_link.go  sessions, shortcuts, the answer card
//	overlayState      overlay.go      the recording overlay
//	transcribeState   feature_controller.go  the feature pages (Transcribe, Translate, Rewrite)
//	historyState      history_controller.go the History page
//	appEnhanceState   appenhance.go   App enhancement: the groups, address reads, the page
//	dictionaryState   dictionary_controller.go  the Dictionary page
//	homeState         home_controller.go Home: usage, the last speech model, the activity calendar
//	onboardingState   onboarding.go   the setup guide
//	scPromptState     settings_shortcuts_family_controller.go  a shortcut another ActNow app uses too: the prompt
//	audioState        settings_audio.go   Settings → Audio, the recording's sounds
//	soundsState       settings_sounds.go  the sounds' presets and previews
//	muteState         mute_link.go    the system's output, muted while recording
//	updateState       updates.go      the updater, an update installed while running
//	notesState        notes_controller.go   the Notes page
//	tasksState        tasks_controller.go   the Tasks page: DeepSeek Harness in the background
//	sgliveBar         sglive_run.go   the SGLive in this app: its bar and process
//	learnState        learn_link.go   the watch that learns from the user's corrections
//	historyAccessState history_access_controller.go  other programs reading the history
//	transcribeSocketState transcribe_socket.go  `Voxt transcribe`'s socket
//	dictionarySocketState dictionary_socket.go  `Voxt dictionary import`'s socket
//	appEnhanceSocketState appenhance_socket.go  `Voxt app-enhancement rules`'s socket
//	meetingState        meeting_link.go meetings (dev builds)
//	meetingOverlayState meeting_overlay_window.go the meeting floating window
//	meetingsState       meetings_controller.go the Meetings page (dev builds)
//
// Add fields to your area's struct, not here.
type app struct {
	win          *mygo.Window // nil in tests
	toasts       []string     // shown by the next build of the view
	undos        []undoToast  // the same, with a way back
	lib          *library
	pictureCheck *pictureCheck // of the model last chosen for SGLive
	// postQueue replaces the window's queue in tests that run real
	// goroutines (the helper's supervisor): they pump it on the test's
	// goroutine. nil: post runs fn at once (other tests).
	postQueue func(func())
	// now is the clock of the view build and the sound previews; tests
	// replace it with a fake one (production keeps time.Now).
	now func() time.Time
	// systemDark is the system's dark appearance, for overlays that follow
	// a system or transparent theme (systemThemeChanged).
	systemDark bool
	events     // events.go: the observers of sessions and the history
	// tabHints counts what the pill's "Tab to switch mode" waits for (voice_pill.go).
	tabHints tabHintCount

	shellState
	settingsState
	transferUI transferController
	helperLink
	trayState
	permissionsState
	familyState
	modelsState
	memoryState
	omniState
	llmDbg llmDebugState // llm_debug.go
	remoteState
	sessionState
	overlayState
	transcribeState
	historyState
	appEnhanceState
	appIconsState
	dictionaryState
	snippetsState
	homeState
	shareState // share_controller.go: the share card and its hat studio
	onboardingState
	scPromptState
	audioState
	soundsState
	muteState
	updateState
	notesState
	tasksState
	answerVoice // tasks_sglive_speak.go
	sgliveState // tasks_sglive.go
	sgliveBar   // sglive_run.go
	announcementsState
	learnState
	historyAccessState
	transcribeSocketState
	mainTranscript transcriptPreview // transcript_preview_controller.go
	dictionarySocketState
	appEnhanceSocketState
	meetingState
	meetingOverlayState
	meetingsState
}

func newApp(lib *library, h *helperHost) *app {
	a := &app{lib: lib, shellState: newShellState(), now: time.Now}
	a.connectEvents() // events.go: who hears of sessions and the history
	a.helperLink.host = h
	a.openShell(lib)
	a.openPermissions()
	a.openFamily()          // family.go: before the models, whose library is the family's
	a.openModels()          // models_controller.go
	a.openAppEnhancement()  // appenhance.go
	a.openAudio()           // settings_audio.go
	a.openHistorySettings() // history_settings_ops.go: the recordings folder, the clean-up
	a.openDictionary()      // dictionary_suggest.go: the suggestions, for the sidebar's count
	a.openTasks()           // tasks_store.go: the tasks of earlier runs
	return a
}

// post runs fn on the main thread and redraws; directly in tests.
func (a *app) post(fn func()) {
	if a.win == nil {
		if a.postQueue != nil {
			a.postQueue(fn)
			return
		}
		fn()
		return
	}
	a.win.Update(fn)
}

// async runs fn on a goroutine; in tests (no window) at once, so that
// views see its results without waiting.
func (a *app) async(fn func()) {
	if a.win == nil {
		fn()
		return
	}
	go fn()
}

// toast shows msg (already translated) as a toast.
func (a *app) toast(msg string) {
	a.toasts = append(a.toasts, msg)
}

// toastUndo is toast with a way back.
func (a *app) toastUndo(msg string, undo func()) {
	a.undos = append(a.undos, undoToast{Text: msg, Undo: undo})
}

// quit releases what the app holds; it runs in App.OnQuit, before the
// library closes.
func (a *app) quit() {
	a.stopTransferWatch()
	a.closeHistoryAccess() // history_access.go: the socket goes first
	a.setVoiceMatching(false)
	a.closeTranscribeSocket()
	a.closeDictionarySocket()
	a.closeAppEnhancementSocket()
	if a.stopLearning != nil {
		a.stopLearning() // learn_link.go: no read goes to a helper that stopped
	}
	a.rememberAskDraft()
	a.savingAskDraft()()
	a.closeSessions() // session_link.go
	a.closeTasks()    // tasks_controller.go
	a.quitSGLive()    // sglive_run.go: before the helper, which releases what it held
	a.silenceAnswer() // tasks_sglive_speak.go
	a.closeOverlay()  // overlay.go
	a.closeBoxWindow()
	a.closeTaskPanel()
	a.destroyTaskResults()
	a.stopMeetingAudioWatch(a.mv.detail)
	a.destroyMeetingOverlay()
	a.destroyMeetingAsk()
	a.closeTray()
	a.closeMute() // mute_link.go: the output back before the helper goes
	a.stopHelper()
	if a.models != nil {
		a.models.Close() // a download stops; what came is kept
	}
	a.closeOmni()       // models_omni.go: the speech models' servers
	a.closeMeetingANE() // meeting_ane.go: voxtnew-ane
	a.closeFamily()     // family.go: the runtime file goes
	a.closeShell()
}
