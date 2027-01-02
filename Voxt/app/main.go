// VoxtNew is a voice input app for macOS on local models only (speech
// recognition on sglang-omni's native MLX servers, language models in a
// process of their own): press a shortcut to transcribe what you say into
// any text field, to
// translate speech or the selection, or to rewrite the selection (or write
// new text) from a spoken instruction, with per-app scene rules. The
// window is MyGo native UI in Go; a small Swift helper (voxtnew-helper)
// records the microphone, watches the keyboard and reads browser URLs.
//
// Package main is the UI (views and their state); the domain lives in
// internal/ (see docs/architecture.md). main only wires them together:
// each step is a function in the file of the area that owns it.
package main

import (
	"log"
	"os"
	"path/filepath"
	"runtime"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/plugins/updater"
	"github.com/egoist/mygo/plugins/updater/native"

	// MyGo's own strings (a text field's menu, a dialog's buttons) in
	// Chinese, when the app shows it (showLanguage).
	_ "github.com/egoist/mygo/locales/zh-Hans"
	"github.com/sgl-project/sglang-omni/Voxt/internal/announce"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/updates"
)

func main() {
	if len(os.Args) == 2 && os.Args[1] == accessibilityCheckArg {
		printAccessibilityStatus()
		return
	}
	// Fixture demo builds return before any application data or service wiring.
	if directory := os.Getenv("VOXTNEW_DEMO_DIR"); directory != "" {
		if err := runMeetingDemo(directory); err != nil {
			log.Fatal(err)
		}
		return
	}
	// `Voxt history …` (history_cli.go) only talks to the running app: no
	// window, no data, no lock.
	if len(os.Args) > 1 && os.Args[1] == "history" {
		os.Exit(runHistoryCLI(os.Args[2:]))
	}
	// `Voxt transcribe FILE` (transcribe_cli.go) too: the running app
	// recognises what it sends.
	if len(os.Args) > 1 && os.Args[1] == "transcribe" {
		os.Exit(runTranscribeCLI(os.Args[2:]))
	}
	// `Voxt dictionary import FILE` (dictionary_cli.go) too: the running
	// app merges the terms it sends.
	if len(os.Args) > 1 && os.Args[1] == "dictionary" {
		os.Exit(runDictionaryCLI(os.Args[2:]))
	}
	// `Voxt app-enhancement rules` (appenhance_cli.go) too: the running
	// app reads or updates its App enhancement rules without a restart.
	if len(os.Args) > 1 && os.Args[1] == "app-enhancement" {
		os.Exit(runAppEnhancementCLI(os.Args[2:]))
	}
	// Settings commands use an explicit library. Confirmed edits take the app lock.
	if len(os.Args) > 1 && os.Args[1] == "settings" {
		os.Exit(settingsCLI(os.Args[2:], os.Stdin, os.Stdout, os.Stderr))
	}
	// The languages VoxtNew is written in, of which MyGo shows one
	// (showLanguage, settings_locale.go).
	mygo.App.SetLanguages(i18n.Supported()...)
	// The update check of -tags updatecheck builds (update_check.go) runs
	// instead of the app: no window, no data, no lock.
	if out := argAfter("--update-check"); out != "" && updateCheck != nil {
		updateCheck(out)
		return
	}
	// The overlay check (overlay_check.go) runs instead of the app: no
	// data, no lock, no helper.
	if dir := overlayCheckDir(); dir != "" {
		runOverlayCheck(dir)
		return
	}
	// The logs' screenshots of -tags logscheck builds (logs_check.go): a
	// window of their own over a temporary library, no lock, no helper.
	if dir := argAfter("--logs-check"); dir != "" && logsCheck != nil {
		logsCheck(dir)
		return
	}
	// The packaged app's smoke run (smoke.go, scripts/mac-regress.sh): its
	// own data, no window, no lock.
	if dir := argAfter("--smoke"); dir != "" {
		os.Exit(runSmoke(dir))
	}
	// Dev builds are "VoxtNew Dev"; share data with the installed app.
	if err := nameApp(); err != nil {
		log.Fatal(err)
	}
	// One VoxtNew at a time (one library, one set of global shortcuts);
	// a second launch shows the first one's window.
	if !mygo.App.RequestSingleInstanceLock() {
		return
	}
	// Updates (updates.go): the update window in native UI, in the
	// language VoxtNew shows (App.Locale), checking once a day; it
	// installs only when the user says so, unless they turn on
	// Settings → About → Install updates automatically.
	mygo.Use(native.New(updater.Options{}))

	home, err := mygo.App.Path(mygo.PathUserData)
	if err != nil {
		log.Fatal(err)
	}
	// The data folder may have moved (Settings → Storage); a move or an
	// erase asked for finishes here, before the library opens.
	dataDir, libraryKeys, err := datadir.ResolveWithLibraryKeys(home, libraryHasKey) // internal/datadir
	if err != nil {
		showFatal(err)
		return
	}
	resources, _ := mygo.App.Path(mygo.PathResources)
	logDir, _ := mygo.App.Path(mygo.PathLogs)
	cacheDir, _ := mygo.App.Path(mygo.PathCache)

	// Wiring: one call per area, each defined in the file of that area.
	lib, err := openLibrary(dataDir) // library.go
	if err != nil {
		showFatal(err) // shell.go: explains, then quits
		return
	}
	h := newHelperHost(resources, logDir) // helperlink.go
	a := newApp(lib, h)                   // app.go
	if runtime.GOOS == "darwin" {
		a.accessWatch.probe = freshAccessibility
	}
	a.dataHome = home                             // settings_storage.go
	a.openIcons(cacheDir)                         // appicons.go
	a.omniCache = filepath.Join(cacheDir, "omni") // models_omni.go: Whisper's folders
	a.muteJournal = outputJournal(home, cacheDir) // mute_link.go
	a.connectShell(logDir)                        // shell.go
	a.connectHelper()                             // helperlink.go
	if endpoint := os.Getenv(sgliveEnv); endpoint != "" {
		a.useSGLive(endpoint) // tasks_sglive.go
		if os.Getenv(sgliveSpeakEnv) == "1" {
			a.sayAnswer = sayAloud // tasks_sglive_speak.go
		}
	}
	a.recheckTaskTold() // settings_tasks_controller.go
	// A microphone that opens again as the Mac wakes would surprise the user.
	mygo.Power.OnSuspend(func() { a.post(a.closeSGLive) })
	mygo.BindAs("TranscriptPreview", transcriptPreviewBridge{a})
	// A release without an update feed (2.0.x) checks GitHub's releases
	// (updates_github.go); a development build has no updater: no Check
	// for Updates…, and About says so.
	v := mygo.App.Version()
	switch updates.BuildBackend(mygo.Updater.HasFeed(), checksReleases(runtime.GOOS, mygo.IsDev(), v)) {
	case updates.FeedUpdates:
		a.upd = pluginUpdates{}
	case updates.GitHubUpdates:
		r := newReleaseUpdates(a.settings, releasesURL, v, a.checkReleasesNow)
		r.bgCheck = func() { a.post(a.checkReleasesBackground) }
		a.upd = r
	}
	a.bundleStale = h.stale
	a.connectUpdates()                    // updates.go
	a.keepReleaseCard(mygo.App.Version()) // updates_github.go
	a.startFamily()                       // family.go: the manifest, the other ActNow apps, the first start's migration
	// Out of the Dock from launch: an app that starts in the Dock and
	// turns accessory once launched may keep its Dock icon (#3918).
	a.applyDock() // tray.go

	mygo.App.WhenReady(func() {
		a.openWindow() // shell.go
		if libraryKeys != nil && len(libraryKeys.Values) > 0 {
			a.importLibraryKeys(libraryKeys)
			libraryKeys = nil
		}
		a.probeOmniRuntime()         // models_omni.go: the models page warns without one
		a.systemThemeChanged()       // settings_overlay_controller.go: overlays that follow the system
		a.applyBeta()                // updates.go: betas or not, before the first check
		a.loadUpdates()              // updates.go: restore persisted update state for sidebar and tray
		a.startHelper()              // helperlink.go
		a.openTray()                 // tray.go: the menu bar icon, close to the menu bar
		a.loadAskDraft()             // rewrite_box_draft.go: what was typed in Ask and not sent
		a.loadSessions()             // session_keep.go: the sessions of the last run
		a.applyDock()                // tray.go: in the Dock or not
		a.connectWindowLife()        // tray.go
		a.watchBundle()              // updates.go: an update installed while it runs
		a.watchReleases()            // updates_github.go: the daily check without a feed
		a.expireRecordings()         // history_retry.go: recordings kept for a retry, past their time
		a.expireMeetingAudio()       // meeting_audio.go: a failed meeting's recording, past its 7 days
		a.openHistoryAccess()        // history_access.go: the socket, when the setting is on
		a.openTranscribeSocket()     // transcribe_socket.go: `Voxt transcribe`
		a.openDictionarySocket()     // dictionary_socket.go: `Voxt dictionary import`
		a.openAppEnhancementSocket() // appenhance_socket.go: `Voxt app-enhancement rules`
		a.announceURL = announce.URL
		a.checkAnnouncements() // announcements.go
		// Resume a saved sync only in builds where the user can stop it.
		if _, ok := any(&a.settingsStorageLocalUI).(interface{ clearTransferPassword() }); ok {
			a.loadTransferPreferences()
		}
		mygo.App.OnSecondInstance(func([]string, string) { a.post(a.showMainWindow) })
	})
	mygo.App.OnQuit(func() {
		a.quit()
		lib.close()
	})
	if err := mygo.App.Run(); err != nil {
		log.Fatal(err)
	}
}

// nameApp names the app Voxt (the update window, the single-instance
// lock) and keeps its data, logs and cache in the VoxtNew folders that
// MyGo named after the app before 2.0.0, where testers' libraries are.
func nameApp() error {
	mygo.App.SetName("VoxtNew")
	for _, p := range []mygo.PathName{mygo.PathUserData, mygo.PathLogs, mygo.PathCache} {
		dir, err := mygo.App.Path(p)
		if err != nil {
			return err
		}
		mygo.App.SetPath(p, dir)
	}
	mygo.App.SetName("Voxt")
	return nil
}
