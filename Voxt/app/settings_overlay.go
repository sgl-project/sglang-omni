package main

// Settings → Appearance → Recording bar: where the recording overlay shows,
// what it says while you speak and how opaque it is (settings.Overlay). A
// change moves the overlay at once when it shows. Its colours, corners and
// alignment are in the settings file only (settings_file_only.go).

import (
	"fmt"
	"slices"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// overlayForm is the section's controls.
type overlayForm struct {
	position                int // 0 bottom, 1 top
	opacity, radius, margin float64
	showTime                bool
	liveText                bool
	liveLayout              int // 0 one line, 1 lines (Overlay.LiveLines)
	align                   int // 0 centred, 1 left (Overlay.Align)
	colors                  int // 0 as Appearance, 1 light, 2 dark (Overlay.Face)
	// saveAt is when the last change waits to be saved (zero: saved).
	saveAt time.Time
}

// overlayMargins are Distance from the edge's choices.
var overlayMargins = []float64{24, 48, 96, 160, 240}

// overlayOpacities are Opacity's choices.
var overlayOpacities = []float64{0.6, 0.8, 1}

func overlaySettings(c *ui.Context, state settingsOverlayViewState, actions settingsOverlayActions, local *overlayForm) {
	if settingsSearchQuery == "" {
		ui.Column(c).Shrink(0).Children(func() {
			groupTitle(c, i18n.T("Recording bar"), nil)
			overlayPreview(c, &state, local)
		})
	}
	settingGroup(c, "", func() {
		settingRow(c, "ov-position", i18n.T("Position"), "", func() {
			if segmented(c.Key("ov-position-seg"), &local.position, state.PositionOptions...).Label(i18n.T("Position")).Changed() {
				actions.overlayEdited()
			}
		})
		title := i18n.T("Words as you speak")
		settingRow(c, "ov-live", title, "", func() {
			if toggle(c.Key("ov-live-switch"), &local.liveText).Label(title).Changed() {
				// The layout is the user's choice (#7273): turning the words off
				// must not force Lines, and turning them back on keeps the layout
				// they had before, even when One line was chosen by hand.
				actions.overlayEdited()
			}
		})
		title = i18n.T("Live text layout")
		settingRow(c, "ov-lines", title, "", func() {
			if segmented(c.Key("ov-lines-seg"), &local.liveLayout, state.LiveLayoutOptions...).Label(title).Disabled(!local.liveText).Changed() {
				actions.overlayEdited()
			}
		})
		settingRow(c, "ov-opacity", i18n.T("Opacity"), "", func() {
			values := slices.Clone(overlayOpacities)
			choice := slices.Index(values, local.opacity)
			if choice < 0 { // the settings file's own
				values = append(values, local.opacity)
				slices.Sort(values)
				choice = slices.Index(values, local.opacity)
			}
			labels := make([]string, len(values))
			for i, value := range values {
				labels[i] = fmt.Sprintf("%.0f%%", value*100)
			}
			if segmented(c.Key("ov-opacity-seg"), &choice, labels...).Label(i18n.T("Opacity")).Changed() {
				local.opacity = values[choice]
				actions.overlayEdited()
			}
		})
		title = i18n.T("Distance from the edge")
		settingRow(c, "ov-margin", title, "", func() {
			margins := slices.Clone(overlayMargins)
			if !slices.Contains(margins, local.margin) { // the settings file's own
				margins = append(margins, local.margin)
				slices.Sort(margins)
			}
			labels := make([]string, len(margins))
			for i, margin := range margins {
				labels[i] = i18n.T("%d pt", int(margin))
			}
			selected := labels[slices.Index(margins, local.margin)]
			if ui.Select(c.Key("ov-margin-select"), &selected, labels).Label(title).Width(px(c.Theme(), 110)).Changed() {
				local.margin = margins[slices.Index(labels, selected)]
				actions.overlayEdited()
			}
		})
	})
}
