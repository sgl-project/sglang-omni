package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// settingsSectionCatalogEntry is a section of the settings dialog.
type settingsSectionCatalogEntry struct{ id, title, en string }

func settingsSections(tasksOn, sglive bool) []settingsSectionCatalogEntry {
	return slices.DeleteFunc(buildSettingsSections(i18n.CurrentTranslator()), func(s settingsSectionCatalogEntry) bool {
		return s.id == "tasks" && !tasksOn || s.id == "sglive" && !sglive
	})
}

func buildSettingsSections(translator *i18n.Translator) []settingsSectionCatalogEntry {
	return []settingsSectionCatalogEntry{
		{"general", translator.T("General"), "General language menu bar login"},
		{"models", translator.T("Speech models"), "Speech models download delete install recognition"},
		{"language-models", translator.T("Language models"), "Language models services providers API"},
		{"permissions", translator.T("Permissions"), "Permissions microphone accessibility privacy"},
		{"audio", translator.T("Audio"), "Audio microphone input device sounds silence"},
		{"shortcuts", translator.T("Shortcuts"), "Shortcuts hotkeys keys fn"},
		{"tasks", translator.T("Tasks"), "Tasks DeepSeek Harness shortcut task folder ask before changing other files permission"},
		{"sglive", "SGLive", "SGLive voice control screen mouse keyboard microphone model"},
		{"appearance", translator.T("Appearance"), "Appearance theme color palette transparency size sidebar overlay style position opacity corners recording pill"},
		{"privacy", translator.T("Privacy"), "Privacy history audio logs"},
		{"storage", translator.T("Storage"), "Storage disk data folder reset"},
		{"experimental", translator.T("Experimental"), "Experimental sessions session shortcuts history"},
		// "About" in English: "Diagnostics and about" does not fit the
		// column in bold; Chinese keeps 诊断与关于, which does.
		{"about", translator.X("settings section", "About"), "Diagnostics about version bug report"},
	}
}

type settingsDialogSectionViewState struct {
	ID      string `json:"id"`
	Title   string `json:"title"`
	English string `json:"english"`
}

type settingsDialogViewState struct {
	Open         bool                             `json:"open"`
	Path         string                           `json:"path"`
	ShownPath    string                           `json:"shown_path"`
	Sections     []settingsDialogSectionViewState `json:"sections"`
	General      *settingsGeneralViewState        `json:"general,omitempty"`
	Models       *settingsModelsViewState         `json:"models,omitempty"`
	Remote       *remoteViewState                 `json:"language_models,omitempty"`
	Permissions  *permissionsViewState            `json:"permissions,omitempty"`
	Audio        *settingsAudioViewState          `json:"audio,omitempty"`
	Overlay      *settingsOverlayViewState        `json:"overlay,omitempty"`
	Shortcuts    *settingsShortcutsViewState      `json:"shortcuts,omitempty"`
	Tasks        *settingsTasksViewState          `json:"tasks,omitempty"`
	SGLive       *settingsSGLiveViewState         `json:"sglive,omitempty"`
	Appearance   *settingsAppearanceViewState     `json:"appearance,omitempty"`
	Privacy      *settingsPrivacyViewState        `json:"privacy,omitempty"`
	Storage      *settingsStorageViewState        `json:"storage,omitempty"`
	Experimental *settingsExperimentalViewState   `json:"experimental,omitempty"`
	About        *settingsAboutViewState          `json:"about,omitempty"`
	Updates      *updatesViewState                `json:"updates,omitempty"`
	// SGLiveAsk is the question before tasks first go to an SGLive gateway.
	SGLiveAsk string `json:"sglive_ask,omitempty"`
}

// settingsModelsViewState is Settings → Speech models: the models of
// this Mac, the setup guide's way back and the remote speech services.
type settingsModelsViewState struct {
	Models      modelsViewState         `json:"models"`
	BackBar     onboardingBackViewState `json:"back_bar"`
	RemoteCards remoteCardsViewState    `json:"remote_cards"`
}

func buildSettingsDialogViewState(sections []settingsSectionCatalogEntry, open bool, currentPath, shownPath string) settingsDialogViewState {
	state := settingsDialogViewState{Open: open, Path: currentPath, ShownPath: shownPath}
	for _, section := range sections {
		state.Sections = append(state.Sections, settingsDialogSectionViewState{
			ID: section.id, Title: section.title, English: section.en,
		})
	}
	return state
}
