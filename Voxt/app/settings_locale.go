package main

// The language VoxtNew shows (shell_settings.go): applying it, the
// system's, and the language MyGo shows.

import (
	"sync/atomic"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// applyLocale switches the UI to the settings' language, or the system's,
// and rebuilds the native menu (and the menu bar icon's) in it.
func (a *app) applyLocale() {
	tag := a.prefs.General.Language
	if tag == "" {
		tag = a.systemLocale
	}
	previous := i18n.Locale()
	i18n.SetLocale(tag)
	if previous != i18n.Locale() && !a.transferUI.warning {
		a.transferUI.status, a.transferUI.last = "", ""
	}
	if len(a.problemCode) > 0 {
		// The problems' cards hold text translated when they were posted.
		a.checkModels()
		a.checkHelper()
	}
	a.syncMeetingOverlay()
	if a.hasMenu { // the app runs: MyGo's locale waits for its main loop
		showLanguage(i18n.Locale())
	}
	if i18n.Locale() != a.menuLocale {
		a.buildMenu()
		a.buildTrayMenu() // tray.go
	}
	a.loadSettingsForm() // its labels are translated
}

// systemLanguage is the user's first preferred language, as the system
// lists them, "" when it lists none: the language VoxtNew follows unless
// the settings name one. (Before MyGo 0.5, mygo.App.Locale; it is now the
// language the app shows, of those it is written in.)
func systemLanguage() string {
	if langs := mygo.App.PreferredLanguages(); len(langs) > 0 {
		return langs[0]
	}
	return ""
}

// showLanguage makes tag, one of i18n.Supported, the language MyGo shows
// (mygo.App.SetLocale; the languages are main's SetLanguages): its own
// strings say it, and the text engine lays the windows' text out in it.
// Without it, MyGo 0.5 lays out every text as English, which on macOS
// gives Chinese punctuation at the end of a line its full width (a face
// of the overlay ending in "。" 6 DIPs wider than with 0.4.8). MyGo keeps
// it for the next launch as the app's language (AppleLanguages in its
// defaults), which AppKit's own texts then say. Main thread, once the app
// is ready.
func showLanguage(tag string) {
	if mygo.App.Locale() != tag {
		mygo.App.SetLocale(tag)
	}
}

// systemLanguages are the languages the user reads, as the system lists
// them (mygo.App.PreferredLanguages), read when the window opens: MyGo
// answers on its main thread, which a session must not wait for. They
// pick the Chinese script of dictation (session.Config.Languages).
var systemLanguages atomic.Pointer[[]string]

func readSystemLanguages() {
	langs := mygo.App.PreferredLanguages()
	systemLanguages.Store(&langs)
}

// readingLanguages are the systemLanguages, nil before the window opens.
func readingLanguages() []string {
	if p := systemLanguages.Load(); p != nil {
		return *p
	}
	return nil
}
