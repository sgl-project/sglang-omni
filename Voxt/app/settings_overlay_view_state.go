package main

import (
	"math"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// overlayPositions are the values of Overlay.Position, by segment.
var overlayPositions = []string{"bottom", "top"}

type settingsOverlayPreviewState struct {
	Position string  `json:"position"`
	Opacity  float64 `json:"opacity"`
	Radius   float64 `json:"radius"`
	Margin   float64 `json:"margin"`
	ShowTime bool    `json:"show_time"`

	pill       sessionOverlayViewState
	faceRadius float32
	faceAlpha  float32
	palette    string
	font       string
	dark       bool
}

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
	// Palette is the appearance's accent the preview's pill takes.
	Palette string `json:"palette,omitempty"`
	// Font is the resolved reading font for the preview's pill.
	Font string `json:"font,omitempty"`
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
		Position: position, PositionOptions: []string{translator.T("Bottom center"), translator.T("Top center")},
		Opacity: overlay.Opacity, Radius: overlay.Radius, Margin: overlay.Margin, ShowTime: overlay.ShowTime,
		LiveText: !overlay.HideLiveText, LiveLayout: liveLayout,
		LiveLayoutOptions: []string{translator.T("One line"), translator.T("Lines")},
		Colors:            colors, ColorsOptions: []string{translator.T("As Appearance"), translator.T("Light"), translator.T("Dark")},
		Align:        map[string]int{settings.AlignLeft: 1}[overlay.Align],
		AlignOptions: []string{translator.T("Centered"), translator.T("Left")},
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

// previewState is the preview's pill and face, projected through the
// session overlay's production builders so the preview draws what the
// overlay draws; the renderer stays a view and reads only this state.
// dark: the face the preview draws (Overlay.Dark, resolved by the caller).
func (f *overlayForm) previewState(palette, font string, dark bool) settingsOverlayPreviewState {
	overlay := f.overlay()
	return settingsOverlayPreviewState{
		Position: overlay.Position, Opacity: overlay.Opacity, Radius: overlay.Radius,
		Margin: overlay.Margin, ShowTime: overlay.ShowTime,
		pill: buildSessionOverlayViewState(i18n.CurrentTranslator(), sessionOverlayProjectionInput{
			Snapshot: previewSession(), Mode: ovRecording, ShowTime: overlay.ShowTime,
		}, time.Now()),
		faceRadius: faceRadius(overlay, ovRecording, layout.PillH),
		faceAlpha:  layout.FaceAlpha(overlay),
		palette:    palette,
		font:       font,
		dark:       dark,
	}
}
