package main

import (
	"strings"

	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type generalSettingsCacheKey struct {
	reads    string // readingLanguages
	revision uint64
	locale   string
}

func (a *app) generalSettingsModel() settingsGeneralViewState {
	key := generalSettingsCacheKey{revision: a.settingsRevision, locale: i18n.Locale(), reads: strings.Join(readingLanguages(), " ")}
	if a.generalCache.valid && a.generalCache.key == key {
		return a.generalCache.state
	}
	state := buildSettingsGeneralViewState(i18n.CurrentTranslator(), a.prefs, readingLanguages())
	a.generalCache.key, a.generalCache.state, a.generalCache.valid = key, state, true
	return state
}

func (a *app) setAppLanguage(languageTag string) {
	a.updateSettings(func(current *settings.Settings) { current.General.Language = languageTag })
}

// setMainLanguage sets the main language (a lang code, "" = the app's)
// and takes it off the other languages.
func (a *app) setMainLanguage(languageCode string) {
	a.updateSettings(func(current *settings.Settings) {
		current.General.MainLanguage = languageCode
		current.General.OtherLanguages = withoutLanguage(current.General.OtherLanguages, session.MainLanguage(*current, i18n.Locale()))
	})
}

// setChineseScript writes Chinese speech in script, "zh-Hans" or
// "zh-Hant"; "" lets Voxt pick it (session.SpeechScript). The main
// language's tag holds it.
func (a *app) setChineseScript(script string) {
	main := lang.Canonical(session.MainLanguage(a.prefs, i18n.Locale()))
	if script != "" {
		main += strings.TrimPrefix(script, "zh")
	}
	a.setMainLanguage(main)
}

func (a *app) addOtherLanguage(languageCode string) {
	a.updateSettings(func(current *settings.Settings) {
		if !slices.Contains(current.General.OtherLanguages, languageCode) {
			current.General.OtherLanguages = append(slices.Clone(current.General.OtherLanguages), languageCode)
		}
	})
}

func (a *app) removeOtherLanguage(languageCode string) {
	a.updateSettings(func(current *settings.Settings) {
		current.General.OtherLanguages = withoutLanguage(current.General.OtherLanguages, languageCode)
	})
}

func (a *app) setMenuBar(on bool) {
	a.updateSettings(func(current *settings.Settings) {
		current.General.MenuBar = on
		if !on {
			current.General.HideDock = false // VoxtNew must stay reachable
		}
	})
}

func (a *app) setDock(on bool) {
	a.updateSettings(func(current *settings.Settings) {
		current.General.HideDock = !on
		if !on {
			current.General.MenuBar = true // VoxtNew must stay reachable
		}
	})
}

func (a *app) setOpenAtLogin(on bool) {
	a.updateSettings(func(current *settings.Settings) { current.General.LaunchAtLogin = on })
}
