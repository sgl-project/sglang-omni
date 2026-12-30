package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// settingsSectionCatalogEntry is a section of the settings dialog.
type settingsSectionCatalogEntry struct{ id, title, en string }

// settingsSections are the sections without the other hidden features and
// those this Voxt does not contain. Vocode stays to reopen it while off,
// but not where it cannot run at all.
func settingsSections(features settings.Features) []settingsSectionCatalogEntry {
	sections := buildSettingsSections(i18n.CurrentTranslator())
	return slices.DeleteFunc(sections, func(s settingsSectionCatalogEntry) bool {
		if s.id == labTasks {
			return !tasksRunHere()
		}
		return features.IsHidden(s.id) || s.id == "sglive" && !sgliveShipped()
	})
}

func buildSettingsSections(translator *i18n.Translator) []settingsSectionCatalogEntry {
	return []settingsSectionCatalogEntry{
		{"models", translator.T("Models"), "Speech models LLM services download delete install recognition"},
		{"general", translator.T("General"), "General language menu bar tray taskbar login"},
		{"shortcuts", translator.T("Shortcuts"), "Shortcuts hotkeys keys fn"},
		{"languages", translator.T("Languages"), "Languages language Chinese English"},
		{"appearance", translator.T("Appearance"), "Appearance theme color palette transparency size sidebar overlay style position opacity corners recording pill card material opaque frosted"},
		{"audio", translator.T("Microphone and sound"), "Audio microphone input device sounds silence"},
		{"privacy", translator.T("Privacy"), "Privacy history audio logs"},
		{"storage", translator.T("History and storage"), "Storage disk data folder reset"},
		{"permissions", translator.T("Permissions"), "Permissions microphone accessibility privacy"},
		{"about", translator.X("settings section", "About"), "Diagnostics about version bug report"},
		{"language-models", translator.T("LLM"), "Language models LLM services providers API"},
		{"transcribe", translator.T("Transcribe"), "Transcribe dictation shortcut LLM polish review before inserting end word instructions clean-up rules test"},
		{"translate", translator.T("Translate"), "Translate shortcut target language review before inserting instructions rules test"},
		{"rewrite", translator.T("Rewrite"), "Rewrite shortcut review before inserting instructions rules test"},
		{"meetings", translator.T("Meetings"), "Meetings speakers summary captions translation detect recording instructions correction template test"},
		{"sglive", "SGLive", "SGLive voice control screen mouse keyboard microphone model shortcut"},
		{labTasks, translator.T("Vocode"), "Vocode model folder backup capsule agent"},
		{"how-it-works", translator.T("How it works"), "How it works Lab changes defaults dictionary about the speech"},
		{"app-enhancement", translator.T("App rules"), "App rules enhancement instructions websites browsers"},
		{"experiments", translator.T("Experiments"), "Experiments Lab sessions early"},
	}
}

type settingsDialogSectionViewState struct {
	ID      string `json:"id"`
	Title   string `json:"title"`
	English string `json:"english"`
}

// settingsDialogSearchSectionState keeps the state that a section shares with
// other sections while the global results build every section in turn.
type settingsDialogSearchSectionState struct {
	Feature *featureViewState     `json:"feature,omitempty"`
	Choice  *modelChoiceViewState `json:"choice,omitempty"`
	Test    *labTestViewState     `json:"test,omitempty"`
}

type settingsDialogViewState struct {
	Open                bool                                        `json:"open"`
	Path                string                                      `json:"path"`
	ShownPath           string                                      `json:"shown_path"`
	Sections            []settingsDialogSectionViewState            `json:"sections"`
	SearchSectionStates map[string]settingsDialogSearchSectionState `json:"search_section_states,omitempty"`
	General             *settingsGeneralViewState                   `json:"general,omitempty"`
	Models              *settingsModelsViewState                    `json:"models,omitempty"`
	Permissions         *permissionsViewState                       `json:"permissions,omitempty"`
	Audio               *settingsAudioViewState                     `json:"audio,omitempty"`
	Overlay             *settingsOverlayViewState                   `json:"overlay,omitempty"`
	Shortcuts           *settingsShortcutsViewState                 `json:"shortcuts,omitempty"`
	Feature             *featureViewState                           `json:"feature,omitempty"`
	Choice              *modelChoiceViewState                       `json:"choice,omitempty"` // the feature's models
	Meeting             *settingsMeetingViewState                   `json:"meeting,omitempty"`
	SGLive              *settingsSGLiveViewState                    `json:"sglive,omitempty"`
	Lab                 *labViewState                               `json:"lab,omitempty"`
	Test                *labTestViewState                           `json:"lab_test,omitempty"` // the instructions the section shows
	Tasks               *settingsTasksViewState                     `json:"tasks,omitempty"`
	Experiments         *settingsExperimentalViewState              `json:"experiments,omitempty"`
	AppRules            *appEnhancementViewState                    `json:"app_rules,omitempty"`
	Appearance          *settingsAppearanceViewState                `json:"appearance,omitempty"`
	Privacy             *settingsPrivacyViewState                   `json:"privacy,omitempty"`
	Storage             *settingsStorageViewState                   `json:"storage,omitempty"`
	About               *settingsAboutViewState                     `json:"about,omitempty"`
	Updates             *updatesViewState                           `json:"updates,omitempty"`
}

// settingsModelsViewState is Settings → Models and Settings → LLM services:
// the shared LLM cards, this Mac's models and the remote speech services.
type settingsModelsViewState struct {
	TaskModelHint string                  `json:"task_model_hint,omitempty"`
	Models        modelsViewState         `json:"models"`
	BackBar       onboardingBackViewState `json:"back_bar"`
	RemoteCards   remoteCardsViewState    `json:"remote_cards"`
	Services      remoteCardsViewState    `json:"services"` // the LLM services
	Fallback      fallbackViewState       `json:"fallback"` // If one fails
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
