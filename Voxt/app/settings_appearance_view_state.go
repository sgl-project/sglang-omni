package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsAppearanceViewState struct {
	Theme        int       `json:"theme"`
	ThemeOptions []string  `json:"theme_options"`
	ThemeValues  []string  `json:"theme_values"`
	Scale        int       `json:"scale"`
	ScaleOptions []string  `json:"scale_options"`
	ScaleValues  []float64 `json:"scale_values"`
	Font         int       `json:"font"`
	FontOptions  []string  `json:"font_options"`
	FontValues   []string  `json:"font_values"`
	ReduceMotion bool      `json:"reduce_motion"`
	Notes        bool      `json:"notes"` // the feature is on
	Meetings     bool      `json:"meetings"`
	// Features is the one data-driven list used by the sidebar switches.
	Features []settingsAppearanceFeatureViewState `json:"features,omitempty"`
	// Palette is the saved colour ("#0d9384"), DefaultPalette the one
	// Reset color restores.
	Palette        string `json:"palette"`
	DefaultPalette string `json:"default_palette"`
}

// themeOrder is settings.Themes in the picker's order.
var themeOrder = []string{settings.ThemeSystem, settings.ThemeLight, settings.ThemeDark, settings.ThemeBlack, settings.ThemeTransparent}

var scaleLabels = []string{"90%", "100%", "110%", "125%"}

type settingsAppearanceFeatureViewState struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	On    bool   `json:"on"`
}

func sidebarFeatureStates(translator *i18n.Translator, features settings.Features) []settingsAppearanceFeatureViewState {
	var out []settingsAppearanceFeatureViewState
	for _, group := range navGroups {
		if group.id != "Features" {
			continue
		}
		for _, page := range group.pages {
			id := strings.TrimPrefix(page.path, "/")
			on := !features.IsHidden(id)
			if id == "sglive" {
				on = features.SGLive.On
			}
			out = append(out, settingsAppearanceFeatureViewState{ID: id, Title: pageTitleFor(translator, page.path), On: on})
		}
	}
	return out
}

func buildSettingsAppearanceViewState(translator *i18n.Translator, appearance settings.Appearance, features settings.Features) settingsAppearanceViewState {
	return settingsAppearanceViewState{
		Theme:        max(0, slices.Index(themeOrder, appearance.Theme)),
		ThemeOptions: []string{translator.T("Automatic"), translator.T("Light"), translator.T("Dark"), translator.T("Pure black"), translator.T("Translucent")},
		ThemeValues:  slices.Clone(themeOrder),
		Scale:        max(0, slices.Index(settings.Scales, appearance.Scale)), ScaleOptions: slices.Clone(scaleLabels),
		ScaleValues:  slices.Clone(settings.Scales),
		Font:         max(0, slices.Index(settings.FontPresets, appearance.Font)),
		FontOptions:  []string{translator.T("Sans"), translator.T("Serif"), translator.T("Mono")},
		FontValues:   slices.Clone(settings.FontPresets),
		ReduceMotion: appearance.ReduceMotion,
		Notes:        !features.IsHidden(settings.HideNotes),
		Meetings:     !features.IsHidden(settings.HideMeetings),
		Features:     sidebarFeatureStates(translator, features),
		Palette:      appearance.Palette, DefaultPalette: settings.DefaultPalette,
	}
}
