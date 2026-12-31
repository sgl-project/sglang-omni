package main

import (
	"math"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// overlayPositions are the values of Overlay.Position, by segment.
var overlayPositions = []string{"bottom", "top"}

type settingsOverlayViewState struct {
	Position          int      `json:"position"`
	PositionOptions   []string `json:"position_options"`
	Opacity           float64  `json:"opacity"`
	Radius            float64  `json:"radius"`
	Margin            float64  `json:"margin"`
	ShowTime          bool     `json:"show_time"`
	LiveText          bool     `json:"live_text"`
	LiveLayout        int      `json:"live_layout"`
	LiveLayoutOptions []string `json:"live_layout_options"`
	Colors            int      `json:"colors"` // 0 as Appearance, 1 light, 2 dark (Overlay.Face)
	ColorsOptions     []string `json:"colors_options"`
	Align             int      `json:"align"` // 0 centred, 1 left (Overlay.Align)
	AlignOptions      []string `json:"align_options"`
	// Dark, Palette and Font are the preview's: the bar's appearance,
	// accent and reading font.
	Dark         bool   `json:"dark,omitempty"`
	CardTint     string `json:"card_tint,omitempty"`
	Palette      string `json:"palette,omitempty"`
	CardMaterial string `json:"card_material,omitempty"`
	Font         string `json:"font,omitempty"`
}

func buildSettingsOverlayViewState(translator *i18n.Translator, overlay settings.Overlay) settingsOverlayViewState {
	position := 0
	if overlay.Position == "top" {
		position = 1
	}
	liveLayout := 0
	if overlay.LiveLines {
		liveLayout = 1
	}
	colors := map[string]int{settings.FaceLight: 1, settings.FaceDark: 2}[overlay.Face]
	return settingsOverlayViewState{
		Position: position, PositionOptions: []string{translator.X("overlay position", "Bottom"), translator.X("overlay position", "Top")},
		Opacity: overlay.Opacity, Radius: overlay.Radius, Margin: overlay.Margin, ShowTime: overlay.ShowTime,
		LiveText: !overlay.HideLiveText, LiveLayout: liveLayout,
		LiveLayoutOptions: []string{translator.T("One line"), translator.T("Lines")},
		Colors:            colors, ColorsOptions: []string{translator.T("As Appearance"), translator.T("Light"), translator.T("Dark")},
		Align:        map[string]int{settings.AlignLeft: 1}[overlay.Align],
		AlignOptions: []string{translator.T("Centred"), translator.T("Left")},
	}
}

func (f *overlayForm) overlay() settings.Overlay {
	return settings.Overlay{
		Position: overlayPositions[min(max(f.position, 0), 1)],
		Opacity:  math.Round(f.opacity*100) / 100,
		Radius:   math.Round(f.radius),
		Margin:   math.Round(f.margin),
		ShowTime: f.showTime,

		HideLiveText: !f.liveText,
		LiveLines:    f.liveLayout == 1,
		Face:         []string{"", settings.FaceLight, settings.FaceDark}[min(max(f.colors, 0), 2)],
		Align:        []string{"", settings.AlignLeft}[min(max(f.align, 0), 1)],
	}
}

// preview is the recording bar's state in Settings: a recording with a few
// words, built as a session's is.
func (f *overlayForm) preview(state *settingsOverlayViewState) (sessionOverlayViewState, sessionOverlayLayoutStyle) {
	overlay, snapshot := f.overlay(), previewSession()
	snapshot.Partial = i18n.T("Tuesday’s design review is moved to Thursday at 3 pm. I’ll send the agenda tonight.")
	view := buildSessionOverlayViewState(i18n.CurrentTranslator(), sessionOverlayProjectionInput{
		Snapshot: snapshot, Mode: ovRecording, HideLiveText: overlay.HideLiveText,
	}, snapshot.StoppedAt)
	view.Pill.LivePreview = false // the words as the bar ends up with them
	return view, sessionOverlayLayoutStyle{
		Position: overlay.Position, Opacity: overlay.Opacity, Radius: overlay.Radius, Margin: overlay.Margin,
		LiveLines: overlay.LiveLines, HideLiveText: overlay.HideLiveText, Dark: state.Dark, ReadingFont: state.Font, Opaque: state.CardMaterial == settings.CardMaterialOpaque,
	}
}
