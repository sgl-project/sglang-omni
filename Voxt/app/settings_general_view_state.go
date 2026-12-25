package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsLanguageViewState struct {
	Code  string `json:"code"`
	Label string `json:"label"`
}

type settingsGeneralViewState struct {
	Language            string                      `json:"language"`
	LanguageOptions     []settingsLanguageViewState `json:"language_options"`
	MainLanguage        string                      `json:"main_language"`
	MainLanguageOptions []settingsLanguageViewState `json:"main_language_options"`
	// Chinese is how Chinese speech is written, nil when the main language
	// is not Chinese or Cantonese.
	Chinese            *settingsChineseViewState   `json:"chinese,omitempty"`
	OtherLanguages     []settingsLanguageViewState `json:"other_languages"`
	AvailableLanguages []settingsLanguageViewState `json:"available_languages"`
	CopyResult         bool                        `json:"copy_result"`
	MenuBar            bool                        `json:"menu_bar"`
	Dock               bool                        `json:"dock"`
	CloseToTray        bool                        `json:"close_to_tray"`
	OpenAtLogin        bool                        `json:"open_at_login"`
	Sounds             bool                        `json:"sounds"`
	Tasks              *settingsTasksViewState     `json:"tasks,omitempty"` // while Tasks is on
}

// settingsChineseViewState is the script the main language's tag names,
// "zh-Hans" or "zh-Hant", or the one Voxt picks while the tag names none.
type settingsChineseViewState struct {
	Written string `json:"written"`
}

func buildSettingsChineseViewState(translator *i18n.Translator, main string, reads []string) *settingsChineseViewState {
	if code := lang.Canonical(main); code != "zh" && code != "yue" {
		return nil
	}
	return &settingsChineseViewState{Written: lang.ChineseScript(main, append(slices.Clip(reads), translator.Locale()))} // as session.SpeechScript
}

// mainLanguages are the languages the main language select offers (lang
// codes), most spoken by VoxtNew's users first.
var mainLanguages = []string{"zh", "en", "ja", "ko", "yue", "fr", "de", "es", "pt", "ru", "it", "vi", "th", "id", "ar"}

func buildSettingsGeneralViewState(translator *i18n.Translator, prefs settings.Settings, reads []string) settingsGeneralViewState {
	state := settingsGeneralViewState{
		LanguageOptions: settingsAppLanguageOptions(translator), MainLanguageOptions: settingsMainLanguageOptions(translator),
		CopyResult: prefs.General.CopyResult, MenuBar: prefs.General.MenuBar, Dock: !prefs.General.HideDock,
		CloseToTray: prefs.General.CloseToTray, OpenAtLogin: prefs.General.LaunchAtLogin, Sounds: prefs.Audio.Sounds,
	}
	state.Language = state.LanguageOptions[0].Label
	for _, option := range state.LanguageOptions[1:] {
		if option.Code == prefs.General.Language {
			state.Language = option.Label
		}
	}
	state.MainLanguage = state.MainLanguageOptions[0].Label
	if index := slices.Index(mainLanguages, lang.Canonical(prefs.General.MainLanguage)); index >= 0 {
		state.MainLanguage = state.MainLanguageOptions[index+1].Label
	}

	state.Chinese = buildSettingsChineseViewState(translator, session.MainLanguage(prefs, translator.Locale()), reads)
	mainCode := lang.Canonical(session.MainLanguage(prefs, translator.Locale()))
	otherCodes := withoutLanguage(prefs.General.OtherLanguages, mainCode)
	for _, code := range otherCodes {
		state.OtherLanguages = append(state.OtherLanguages, settingsLanguageViewState{Code: code, Label: settingsLanguageLabel(translator, code)})
	}
	for _, code := range mainLanguages {
		if lang.Canonical(code) == mainCode || slices.ContainsFunc(otherCodes, func(other string) bool {
			return lang.Canonical(other) == lang.Canonical(code)
		}) {
			continue
		}
		state.AvailableLanguages = append(state.AvailableLanguages, settingsLanguageViewState{Code: code, Label: settingsLanguageLabel(translator, code)})
	}
	return state
}

func settingsAppLanguageOptions(translator *i18n.Translator) []settingsLanguageViewState {
	options := []settingsLanguageViewState{{Label: translator.T("Follow the system")}}
	for _, tag := range i18n.Supported() {
		options = append(options, settingsLanguageViewState{Code: tag, Label: i18n.Name(tag)})
	}
	return options
}

func settingsMainLanguageOptions(translator *i18n.Translator) []settingsLanguageViewState {
	options := []settingsLanguageViewState{{Label: translator.T("Same as the app")}}
	for _, code := range mainLanguages {
		options = append(options, settingsLanguageViewState{Code: code, Label: settingsLanguageLabel(translator, code)})
	}
	return options
}

func settingsLanguageLabel(translator *i18n.Translator, code string) string {
	language, ok := lang.Lookup(code)
	if !ok {
		return code
	}
	name := language.NameIn(translator.Locale())
	if language.Native != "" && language.Native != name {
		return translator.T("%s (%s)", name, language.Native)
	}
	return name
}

// withoutLanguage is list without code (in any spelling: "zh", "zh-Hans").
func withoutLanguage(list []string, code string) []string {
	canonical := lang.Canonical(code)
	return slices.DeleteFunc(slices.Clone(list), func(other string) bool {
		return other == code || canonical != "" && lang.Canonical(other) == canonical
	})
}
