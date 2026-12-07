package main

import (
	"slices"
	"strconv"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	settingsSidebarAutomatic = "automatic"
	settingsSidebarNames     = "names"
	settingsSidebarIcons     = "icons"
)

type settingsAppearanceViewState struct {
	Theme          int       `json:"theme"`
	ThemeOptions   []string  `json:"theme_options"`
	ThemeValues    []string  `json:"theme_values"`
	Scale          int       `json:"scale"`
	ScaleOptions   []string  `json:"scale_options"`
	ScaleValues    []float64 `json:"scale_values"`
	Font           int       `json:"font"`
	FontOptions    []string  `json:"font_options"`
	FontValues     []string  `json:"font_values"`
	CustomFont     string    `json:"custom_font,omitempty"`
	Sidebar        int       `json:"sidebar"`
	SidebarOptions []string  `json:"sidebar_options"`
	SidebarValues  []string  `json:"sidebar_values"`
	ReduceMotion   bool      `json:"reduce_motion"`
	// Opening is what the opening's switch shows: off while Reduce motion,
	// which skips the opening, is on; the saved choice is kept for after.
	Opening bool `json:"opening"`
	// OpeningLength is the speed slider's stop: the length's index in
	// OpeningLengthValues (milliseconds, slow to fast), and
	// OpeningLengthOptions says each in seconds; its row shows only while
	// Opening is on.
	OpeningLength        int      `json:"opening_length"`
	OpeningLengthOptions []string `json:"opening_length_options"`
	OpeningLengthValues  []int    `json:"opening_length_values"`
	// Palette is the saved colour ("#0d9384"), DefaultPalette the one
	// Reset color restores.
	Palette        string `json:"palette"`
	DefaultPalette string `json:"default_palette"`
	// Transparent shows the Window transparency slider, from
	// MinTransparency to MaxTransparency percent.
	Transparent     bool    `json:"transparent"`
	MinTransparency float64 `json:"min_transparency"`
	MaxTransparency float64 `json:"max_transparency"`
}

var scaleLabels = []string{"90%", "100%", "110%", "125%"}

func openingLengthLabels(translator *i18n.Translator) []string {
	labels := make([]string, len(settings.OpeningLengths))
	for i, ms := range settings.OpeningLengths {
		n := 2 // "seconds" but for exactly one
		if ms == 1000 {
			n = 1
		}
		labels[i] = translator.N(n, "%s second", "%s seconds", strconv.FormatFloat(float64(ms)/1000, 'f', -1, 64))
	}
	return labels
}

func buildSettingsAppearanceViewState(translator *i18n.Translator, appearance settings.Appearance) settingsAppearanceViewState {
	fontOptions := []string{translator.T("Sans"), translator.T("Serif"), translator.T("Mono")}
	fontValues := slices.Clone(settings.FontPresets)
	fontIndex := slices.Index(fontValues, appearance.Font)
	customFont := ""
	if fontIndex < 0 {
		customFont = appearance.Font
		fontOptions = append(fontOptions, translator.T("Custom"))
		fontValues = append(fontValues, appearance.Font)
		fontIndex = len(fontValues) - 1
	}
	return settingsAppearanceViewState{
		Theme:        max(0, slices.Index(settings.Themes, appearance.Theme)),
		ThemeOptions: []string{translator.T("System"), translator.T("Dark"), translator.T("Light"), translator.T("Transparent")},
		ThemeValues:  slices.Clone(settings.Themes),
		Scale:        max(0, slices.Index(settings.Scales, appearance.Scale)), ScaleOptions: slices.Clone(scaleLabels),
		ScaleValues: slices.Clone(settings.Scales),
		Font:        fontIndex, FontOptions: fontOptions, FontValues: fontValues, CustomFont: customFont,
		Sidebar:              sidebarChoice(appearance),
		SidebarOptions:       []string{translator.T("Automatic"), translator.T("Names and icons"), translator.T("Icons only")},
		SidebarValues:        []string{settingsSidebarAutomatic, settingsSidebarNames, settingsSidebarIcons},
		ReduceMotion:         appearance.ReduceMotion,
		Opening:              appearance.Opening && !appearance.ReduceMotion,
		OpeningLength:        max(0, slices.Index(settings.OpeningLengths, appearance.OpeningMillis)),
		OpeningLengthOptions: openingLengthLabels(translator), OpeningLengthValues: slices.Clone(settings.OpeningLengths),
		Palette: appearance.Palette, DefaultPalette: settings.DefaultPalette,
		Transparent:     appearance.Theme == settings.ThemeTransparent,
		MinTransparency: settings.MinWindowTransparency, MaxTransparency: settings.MaxWindowTransparency,
	}
}

// sidebarChoice chooses the sidebar's layout: automatic, names and icons,
// icons only.
func sidebarChoice(appearance settings.Appearance) int {
	switch {
	case appearance.Rail:
		return 2
	case appearance.RailChosen:
		return 1
	}
	return 0
}
