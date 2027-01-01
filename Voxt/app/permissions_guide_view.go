package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func accessibilityGuideFrame(area, settings mygo.Rectangle) mygo.Rectangle {
	const width, height = 362 + 2*layout.Pad, 88 + 2*layout.Pad
	right, bottom := area.X+area.Width, area.Y+area.Height
	x, y := right-width, bottom-height
	if settings.Width > 0 {
		x, y = settings.X+settings.Width-width, settings.Y+settings.Height
		if y+height > bottom {
			y = bottom - height
			if settings.X+settings.Width+width <= right {
				x = settings.X + settings.Width
			} else if settings.X-width >= area.X {
				x = settings.X - width
			} else {
				x = settings.X
			}
		}
	}
	return mygo.Rectangle{X: max(area.X, min(x, right-width)), Y: max(area.Y, min(y, bottom-height)), Width: width, Height: height}
}

func accessibilityGuideContent(data transfer.Data, encoded []byte, canDrag bool, dismiss func()) mygo.Content {
	icon, _ := ui.DecodeBitmap(encoded) // use the brand microphone if the icon is missing
	return hudContent(func(c *ui.Context) { accessibilityGuideView(c, data, icon, canDrag, dismiss) })
}

func accessibilityGuideView(c *ui.Context, data transfer.Data, icon *ui.Bitmap, canDrag bool, dismiss func()) {
	defer c.Root().Background(ui.Transparent)
	k := tok(c.Theme())
	title := i18n.T("Click + and choose Voxt")
	detail := i18n.T("Look under Recently Requested or select Choose App… to find Voxt.")
	if canDrag {
		title = i18n.T("Drag Voxt into the list")
		detail = i18n.T("Drag this icon or click + to add Voxt. If it’s already listed, turn it on.")
	}
	ui.Column(c).Fill().Padding(layout.Pad).Children(func() {
		faceStyle(c, ui.Row(c), 18, 1).Padding(12).Gap(10).AlignItems(ui.Center).Children(func() {
			tile := ui.Box(c.Key("drag-voxt")).Size(58, 58).Shrink(0).Center()
			if canDrag {
				tile.Label(title).Cursor(ui.CursorGrab).DragData(data, transfer.DragOptions{Operations: transfer.Copy})
				if tile.Hovered() {
					tile.Radius(14).Background(k.Accent.Alpha(.12))
				}
			}
			tile.Children(func() {
				if icon != nil {
					ui.Image(c, icon).Size(56, 56)
				} else {
					ui.Icon(c, icons.VoxtMicrophone.Linear).Size(32, 32).TextColor(k.AccentInk)
				}
			})
			ui.Column(c).Grow(1).MinWidth(0).Gap(4).Children(func() {
				cardRow(c, title).FontWeight(600)
				cardNote(c, detail)
			})
		})
	})
	overlayCloseButton(c, i18n.T("Close"), true, dismiss)
}
