package main

// Settings' previews: the recording bar as it is set, over a picture of a
// desktop; and a small window with the reading font, the interface's size
// and the sidebar. A change shows at once.

import (
	"time"

	"github.com/egoist/mygo/plugins/glass"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	barPreviewH = 170
	// barPreviewNear and barPreviewFar are how far from its edge the bar
	// is at the least and at the most Distance from the edge.
	barPreviewNear, barPreviewFar = 10, 44
	previewMove                   = 200 * time.Millisecond
)

// previewWall is the picture behind the previews: the prototype's --wall.
func previewWall(e ui.Element, dark bool) ui.Element {
	from, mid, to := ui.Hex("#DCDCDC"), ui.Hex("#ECECEC"), ui.Hex("#E2E2E2")
	if dark {
		from, mid, to = ui.Hex("#292929"), ui.Hex("#101010"), ui.Hex("#303030")
	}
	return e.LinearGradient(ui.LinearGradient{Angle: 135, Stops: []ui.GradientStop{{Color: from, At: 0}, {Color: mid, At: .5}, {Color: to, At: 1}}})
}

// overlayPreview is the recording bar's face, drawn by the bar's own code
// at its own size when it fits.
func overlayPreview(c *ui.Context, state *settingsOverlayViewState, form *overlayForm) {
	t := c.Theme()
	view, style := form.preview(state)
	box := ui.Column(c.Key("ov-preview")).Height(barPreviewH).Shrink(0).Radius(px(t, radiusCard)).Border(hairline, tok(t).Ink(.08)).Clip().Label(i18n.T("Preview of the recording bar"))
	const inset = 16
	// LayoutBounds is one frame behind. A resize can keep the same line count
	// and leave no animation to request the next frame.
	width := box.LayoutBounds().W
	box.Draw(func(_ *ui.Painter, r ui.Rect) {
		if r.W != width {
			c.Invalidate()
		}
	})
	available := layout.LinesW
	if width > 0 {
		available = min(available, max(layout.PillW, int(width)-2*inset))
	}
	view.Pill.Frame.W = available
	view.Pill.Frame.H = barPreviewH - 2*barPreviewNear
	overlay := sessionOverlayLayoutFor(&view, sessionOverlayLayoutInput{Overlay: style, SettingsPreview: true, Measure: func(key ovSized) (ovMeasured, bool) {
		w, h := measureText(c, key)
		return ovMeasured{w, h}, true
	}})
	overlay.Width = min(overlay.Width, available)
	w, h := float32(overlay.Width), float32(overlay.Height)
	least, most := overlayMargins[0], overlayMargins[len(overlayMargins)-1]
	off := barPreviewNear + (barPreviewFar-barPreviewNear)*float32(min(max((style.Margin-least)/(most-least), 0), 1))
	previewWall(box, t.Dark).Children(func() {
		// Lines of a document, to see how much shows through.
		ui.Column(c).Absolute().Fill().Padding(16, 40).Gap(13).Children(func() {
			for i, width := range []float32{.82, .94, .7, .9, .55, .86, .64} {
				ui.Box(c.Key(i)).Height(8).WidthPercent(100 * width).Radius(4).Background(tok(t).Ink(.16)).Shrink(0)
			}
		})
		y := barPreviewH - h - off
		if overlay.Top {
			y = off
		}
		row := ui.Row(c.Key("place")).Absolute().Left(inset).Right(inset).Height(h).Justify(ui.Center)
		// Animate to the visible edge so the bar doesn't stop partway through.
		// A newly wrapped line can also put the previous position out of bounds.
		limit := max(float32(0), barPreviewH-h-barPreviewNear)
		target := max(0, min(y, limit))
		y = max(0, min(row.Animate("y", target, previewMove), limit))
		row.Top(y).Children(func() {
			c.SetTheme(sessionCardTheme(state.Palette, state.CardTint, style.Dark, t.Dark && t.Background == ui.Hex("#000000"), false))
			ui.Box(c.Key("bar")).FillWidth().MaxWidth(w).Height(h).PassThrough().Children(func() {
				ui.Box(c).Absolute().Fill().Radius(overlay.Radius).Material(glass.Blur{Radius: 8})
				face := ui.Column(c.Key("face")).Absolute().Left(0).Top(0).Right(0).Bottom(0)
				sessionFace(c, face, overlay.Radius, face.Animate("alpha", overlay.Alpha, previewMove), overlay.Height, &view).Children(func() {
					look := pillLook{lines: overlay.LiveLines, font: style.ReadingFont, w: overlay.Width}
					look.linesW, look.linesH = linesRoom(&view.Pill, overlay.Width, overlay.Height)
					overlayPill(c, &view, look, nil)
				})
			})
			c.SetTheme(t)
		})
	})
}

// windowPreview is a small window: its sidebar and a line in the reading font, at the interface's size.
func windowPreview(c *ui.Context, font string) {
	t := c.Theme()
	k := tok(t)
	stage := ui.Column(c.Key("window-preview")).Shrink(0).Padding(px(t, 14)).AlignItems(ui.Center).Radius(px(t, radiusCard)).Border(hairline, k.Ink(.08)).Clip().Label(i18n.T("Preview of the window"))
	previewWall(stage, t.Dark).Children(func() {
		ui.Row(c).FillWidth().MaxWidth(px(t, 440)).Radius(px(t, 9)).Border(hairline, k.PopLine).Background(k.Bg).Clip().Children(func() {
			side := ui.Column(c.Key("side")).Shrink(0).Padding(px(t, 9), px(t, 7)).Gap(px(t, 3)).Background(k.Sidebar).Clip()
			side.Width(px(t, 116)).Children(func() {
				for i, item := range []struct {
					icon icons.Icon
					name string
				}{{icons.History, i18n.T("History")}, {icons.NotebookBookmark, i18n.T("Dictionary")}, {icons.Notes, i18n.T("Notes")}} {
					row := ui.Row(c.Key(i)).Gap(px(t, 7)).AlignItems(ui.Center).Height(px(t, 24)).Padding(0, px(t, 6)).Radius(px(t, 6))
					if i == 0 {
						row.Background(k.AccentSoft)
					}
					row.Children(func() {
						ui.Icon(c, item.icon.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text70).Shrink(0)
						truncText(c, item.name)
					})
				}
			})
			ui.Column(c).Grow(1).Basis(0).MinWidth(0).Padding(px(t, 12), px(t, 14)).Gap(px(t, 4)).Children(func() {
				caption(c, i18n.T("Today"))
				readingFont(ui.Text(c, i18n.T("Tuesday’s design review is moved to Thursday at 3 pm. I’ll send the agenda tonight.")), font).LineHeight(1.5)
			})
		})
	})
}
