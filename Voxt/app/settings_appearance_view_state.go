package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type sidebarSetting struct {
	Path    string `json:"path"`
	Title   string `json:"title"`
	Visible bool   `json:"visible"`
}

type settingsAppearanceViewState struct {
	Theme        int                                  `json:"theme"`
	ThemeOptions []string                             `json:"theme_options"`
	ThemeValues  []string                             `json:"theme_values"`
	Scale        int                                  `json:"scale"`
	ScaleOptions []string                             `json:"scale_options"`
	ScaleValues  []float64                            `json:"scale_values"`
	Font         int                                  `json:"font"`
	FontOptions  []string                             `json:"font_options"`
	FontValues   []string                             `json:"font_values"`
	ReduceMotion bool                                 `json:"reduce_motion"`
	Features     []settingsAppearanceFeatureViewState `json:"features,omitempty"`
	Sidebar      []sidebarSetting                     `json:"sidebar"`
	// Palette is the saved colour ("#0d9384"), DefaultPalette the one
	// Reset color restores.
	CardTint       string                   `json:"card_tint,omitempty"`
	Palette        string                   `json:"palette"`
	DefaultPalette string                   `json:"default_palette"`
	Background     string                   `json:"background"`
	Presets        []palettePresetViewState `json:"presets"`
}

type palettePresetViewState struct {
	ID         string `json:"id"`
	Name       string `json:"name"`
	Accent     string `json:"accent"`
	Background string `json:"background"`
}

var palettePresetColors = []struct {
	id, accent, background string
}{
	{"default", settings.DefaultPalette, ""},
	{"teal", settings.DefaultPalette, "#eaf5f1"},
	{"midnight", "#2bcfac", "#101817"},
	{"violet", "#6b4fd8", "#f3efff"},
	{"amber", "#a35a00", "#fff5df"},
}

func palettePresetStates(translator *i18n.Translator) []palettePresetViewState {
	presets := make([]palettePresetViewState, 0, len(palettePresetColors))
	for _, preset := range palettePresetColors {
		name := ""
		switch preset.id {
		case "default":
			name = translator.T("Classic")
		case "teal":
			name = translator.T("Teal")
		case "midnight":
			name = translator.T("Midnight")
		case "violet":
			name = translator.T("Violet")
		case "amber":
			name = translator.T("Amber")
		}
		presets = append(presets, palettePresetViewState{
			ID: preset.id, Name: name, Accent: preset.accent, Background: preset.background,
		})
	}
	return presets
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
			if page.path == tasksPath && !tasksRunHere() {
				continue // tasks_platform.go: nothing to show or turn on
			}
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
	var sidebar []sidebarSetting
	for _, group := range navGroups {
		for _, page := range group.pages {
			path := page.path
			if !sidebarOptional(path) {
				continue
			}
			sidebar = append(sidebar, sidebarSetting{
				Path: path, Title: pageTitleFor(translator, path),
				Visible: !features.IsHidden(path[1:]) && !slices.Contains(appearance.SidebarHidden, path[1:]),
			})
		}
	}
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
		Sidebar:      sidebar,
		Features:     sidebarFeatureStates(translator, features),
		CardTint:     appearance.CardTint, Palette: appearance.Palette, DefaultPalette: settings.DefaultPalette,
		Background: appearance.Background, Presets: palettePresetStates(translator),
	}
}
