package main

// Updates: MyGo's updater plugin in native UI (native.Plugin, main.go)
// checks actnow.dev once a day, shows a new version's notes in its
// own window, in the language VoxtNew shows, and installs it (a delta
// when there is one) on the user's word, then offers to restart. Its
// "Check for Updates…" is ours, in the app menu, the menu bar icon's menu,
// the palette and Settings → About, which also shows its two preferences.
// Release builds only: `updates` is put in mygo.json by the release
// workflow (docs/release.md), so other builds cannot update themselves.
//
// The updater replaces Voxt.app while the old version runs. Until it
// restarts, the helper on disk is the new version's: the supervisor does
// not start it (helper.FailUpdated), and appUpdated marks the running
// copy as updated so the sidebar footer control, the tray menu,
// Settings → About and Home offer to restart (checkBundle,
// appbundle.Updated).
//
// Beta updates (Settings → About): betas are in the feed's beta channel
// (https://actnow.dev/updates/voxtnew/beta, whose manifest is the newer
// of the newest beta and release), which MyGo reads only while
// mygo.Updater.SetPrereleases is on (patch 0006);
// the switch is Updates.Beta in VoxtNew's settings, on by default while
// the running version is itself a beta (settings.Updates.BetaOn), and
// applied when the app starts and when it changes (applyBeta).

import (
	"os"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/plugins/updater"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// updateCheck is the update check of -tags updatecheck builds
// (update_check.go, scripts/mac-update-e2e.sh); nil in others.
var updateCheck func(report string)

// argAfter is the argument after flag on the command line ("": none).
func argAfter(flag string) string {
	for i := 1; i+1 < len(os.Args); i++ {
		if os.Args[i] == flag {
			return os.Args[i+1]
		}
	}
	return ""
}

// updateService is what VoxtNew uses of the updater plugin, a fake in
// tests (the plugin's functions panic without it).
type updateService interface {
	// Prefs reads the preferences (updater.json) and whether this build
	// can update itself: I/O, on a goroutine.
	Prefs() updatePrefs
	SetAutomaticChecks(on bool)
	SetAutomaticDownloads(on bool)
	// SetPrereleases makes checks offer betas too (memory only).
	SetPrereleases(on bool)
	// CheckNow checks as the user asked: the update window shows at once.
	CheckNow()
	// CheckBackground checks in the background without opening a window
	// unless an update needs the user's choice.
	CheckBackground()
	// OnChange calls fn on the main thread after the preferences, the time
	// of the last check, or the available/installed version changed.
	OnChange(fn func()) (off func())
}

// updatePrefs is a snapshot of the updater for Settings → About and the
// sidebar update control and tray menu.
type updatePrefs struct {
	Enabled          bool // this build can update itself
	CheckOnly        bool // it only checks GitHub's releases (updates_github.go)
	AutoCheck        bool // checks once a day in the background
	AutoInstall      bool // installs what a background check finds without asking
	LastCheck        time.Time
	AvailableVersion string // latest available update not skipped or installed
	InstalledVersion string // update installed while running, waiting for restart
}

// pluginUpdates is the updater plugin (mygo.Use(native.New(...))).
type pluginUpdates struct{}

func (pluginUpdates) Prefs() updatePrefs {
	return updatePrefs{
		Enabled: mygo.Updater.Enabled(), AutoCheck: updater.AutomaticChecks(),
		AutoInstall: updater.AutomaticDownloads(), LastCheck: updater.LastCheck(),
		AvailableVersion: updater.AvailableVersion(),
		InstalledVersion: updater.InstalledVersion(),
	}
}
func (pluginUpdates) SetAutomaticChecks(on bool)      { updater.SetAutomaticChecks(on) }
func (pluginUpdates) SetAutomaticDownloads(on bool)   { updater.SetAutomaticDownloads(on) }
func (pluginUpdates) SetPrereleases(on bool)          { mygo.Updater.SetPrereleases(on) }
func (pluginUpdates) CheckNow()                       { updater.CheckForUpdates() }
func (pluginUpdates) CheckBackground()                { updater.CheckBackground() }
func (pluginUpdates) OnChange(fn func()) (off func()) { return updater.OnChange(fn) }

// updateState is the updater as the UI sees it.
type updateState struct {
	upd        updateService // nil: no updater (the overlay check)
	updPrefs   updatePrefs   // as Prefs last said
	updKnown   bool          // updPrefs was read
	updLoading bool
	updReload  bool // OnChange arrived while a Prefs read was in flight
	// bundleStale reports that the app on disk is another version than
	// the one running (appbundle.Updated); nil: never (tests set it).
	bundleStale func() bool
	// bundleUpdated is set once it did: the sidebar, tray, Home and About ask to restart.
	bundleUpdated bool
	updUI         updatesLocalUI
	releaseState  // updates_github.go
	projectWatch  projectActivityWatch
}

// The update's card: its ID, and the link of its action, which restarts
// VoxtNew (cardAction).
const (
	problemUpdate = "problem/update"
	linkRelaunch  = "action:relaunch"
)

// bundleWatch is how often the running app looks for an update installed
// in the background.
const bundleWatch = time.Minute

// connectUpdates follows the updater's preferences; main calls it with
// upd and bundleStale set.
func (a *app) connectUpdates() {
	// A card kept from before a restart: the restart finished the update.
	a.setProblem(problemUpdate, "", nil)
	a.updKnown = false
	if a.upd == nil {
		return
	}
	a.upd.OnChange(func() {
		a.post(func() {
			a.updKnown = false
			a.loadUpdates()
			a.checkBundle() // a check may be followed by an install
		})
	})
}

// loadUpdates reads the updater's preferences in the background.
func (a *app) loadUpdates() {
	if a.upd == nil || a.updKnown {
		return
	}
	if a.updLoading {
		a.updReload = true
		return
	}
	a.updLoading, a.updReload = true, false
	upd := a.upd
	a.async(func() {
		p := upd.Prefs()
		a.post(func() {
			prevAvail, prevInst := a.updPrefs.AvailableVersion, a.updPrefs.InstalledVersion
			a.updPrefs, a.updKnown, a.updLoading = p, true, false
			if p.InstalledVersion != "" && !a.bundleUpdated {
				a.appUpdated()
			} else if p.AvailableVersion != prevAvail || p.InstalledVersion != prevInst {
				a.buildTrayMenu()
			}
			if a.updReload {
				a.updKnown, a.updReload = false, false
				a.loadUpdates()
			}
		})
	})
}

func (a *app) availableUpdateVersion() string {
	if a.upd == nil || a.bundleUpdated {
		return ""
	}
	return a.updPrefs.AvailableVersion
}

func (a *app) sidebarUpdateModel() *sidebarUpdateViewState {
	a.loadUpdates()
	return buildSidebarUpdateViewState(i18n.CurrentTranslator(), a.bundleUpdated, a.updPrefs.InstalledVersion, a.availableUpdateVersion())
}

// Set only in the disposable source copy made by the Windows Preview packager.
var previewRevision, previewBuildDate string

func (state *updatesViewState) setPreviewBuild(version, revision, date string) {
	if !state.Preview || len(revision) != 40 || date == "" || version == "" {
		return
	}
	state.PreviewSummary = "Windows Preview · x64 · " + date + " UTC · " + revision[:9]
	state.PreviewCopy = "Voxt Preview " + version + "\nWindows x64\n" + date + " UTC\n" + revision
	state.PreviewRelease = projectWeb + "/releases/tag/voxt-win-preview-v" + version
}

func (a *app) updatesSettingsModel(now time.Time) updatesViewState {
	a.loadUpdates()
	beta := false
	if a.upd != nil {
		beta = a.betaOn()
	}
	state := buildUpdatesViewState(i18n.CurrentTranslator(), updatesViewStateInput{
		Available: a.upd != nil, Known: a.updKnown, Prefs: a.updPrefs,
		BundleUpdated: a.bundleUpdated, Beta: beta, RunningVersion: a.version, Now: now,
	})
	state.Preview = edition.Preview
	state.setPreviewBuild(a.version, previewRevision, previewBuildDate)
	state.Activity = a.projectWatch.view(i18n.CurrentTranslator(), now)
	state.BundledMLX = bundledMLX().detail(i18n.CurrentTranslator())
	a.updUI.autoCheck, a.updUI.autoInstall, a.updUI.beta = state.AutoCheck, state.AutoInstall, state.Beta
	return state
}

// checkForUpdates opens the update window (the menus, the palette,
// Settings → About).
func (a *app) checkForUpdates() {
	if a.upd != nil {
		a.upd.CheckNow()
	}
}

// updateMenuItems is Check for Updates… for a menu (none without the
// updater); act runs a function on the main thread.
func (a *app) updateMenuItems(act func(func()) func(*mygo.MenuItem, *mygo.Window)) []*mygo.MenuItem {
	if a.upd == nil {
		return nil
	}
	return []*mygo.MenuItem{{Label: i18n.T("Check for Updates…"), Click: act(a.checkForUpdates)}}
}

// setAutoCheck and setAutoInstall change the updater's preferences
// (Settings → About), which it saves.
func (a *app) setAutoCheck(on bool) {
	a.updPrefs.AutoCheck = on
	upd := a.upd
	a.async(func() { upd.SetAutomaticChecks(on) })
}

// betaOn reports whether updates include betas: the user's choice, else
// whether this version is a beta.
func (a *app) betaOn() bool { return a.prefs.Updates.BetaOn(a.version) }

// applyBeta tells the updater whether to offer betas; it runs once the
// version is known (main, after openWindow) and when the choice changes.
func (a *app) applyBeta() {
	if a.upd != nil {
		a.upd.SetPrereleases(a.betaOn())
	}
}

// setBeta is the user's choice of Beta updates, which lasts. Changing it
// kicks off a background check in both directions so newer betas show right
// away when turned on and a stale beta offer clears when turned off.
func (a *app) setBeta(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Updates.Beta = &on })
	a.applyBeta()
	if a.upd != nil {
		a.updKnown = false
		a.loadUpdates()
		upd := a.upd
		a.async(upd.CheckBackground)
	}
}

func (a *app) setAutoInstall(on bool) {
	a.updPrefs.AutoInstall = on
	upd := a.upd
	a.async(func() { upd.SetAutomaticDownloads(on) })
}

// watchBundle looks for an update installed while VoxtNew runs, every
// bundleWatch; it runs once the window is open.
func (a *app) watchBundle() {
	if a.bundleStale == nil {
		return
	}
	stale := a.bundleStale
	go func() {
		t := time.NewTicker(bundleWatch)
		defer t.Stop()
		for range t.C {
			if stale() {
				a.post(a.appUpdated)
				return
			}
		}
	}()
}

// checkBundle looks for an installed update once, in the background.
func (a *app) checkBundle() {
	if a.bundleStale == nil || a.bundleUpdated {
		return
	}
	stale := a.bundleStale
	a.async(func() {
		if stale() {
			a.post(a.appUpdated)
		}
	})
}

// appUpdated marks the running copy as updated on disk so the sidebar
// footer control, the tray menu, Settings → About and Home offer to
// restart.
func (a *app) appUpdated() {
	a.bundleUpdated = true
	a.buildTrayMenu()
}

// relaunch restarts VoxtNew into the version on disk: the quit stops the
// helper (OnQuit), the new version starts its own.
func (a *app) relaunch() { appRelaunch() }
