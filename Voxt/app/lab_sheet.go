package main

// The sheet that slides from under the toolbar: Lab's one editor of a text
// (labTextSheet), and an app rule's settings (appenhance_group.go).

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// sheetMotion is one sheet's way in: whether it showed in the last frame.
type sheetMotion struct{ shown bool }

// sheetFrame is a sheet of width while *open. A click outside it or Escape
// closes it, which the returned element's Dismissed reports.
func sheetFrame(c *ui.Context, key string, open *bool, motion *sheetMotion, title, sub string, width float32, body, buttons func()) ui.Element {
	if !*open {
		motion.shown = false
		return ui.Element{}
	}
	t := c.Theme()
	k := tok(t)
	w, h := c.Size()
	return ui.DialogBase(c.Key(key), open, func(backdrop, panel ui.Element) {
		if !motion.shown {
			motion.shown = true
			backdrop.Jump("in", 0)
		}
		in := backdrop.AnimateTo("in", 1, ui.Animation{Duration: 200 * time.Millisecond, Ease: ui.EaseOut})
		backdrop.Column().Justify(ui.Start).AlignItems(ui.Center).Padding(titleBarHeight, 0, 0, 0).Background(k.Shade(.32 * in))
		r := px(t, 12)
		panel.Width(min(w-px(t, 32), px(t, width))).MaxHeight(min(h-titleBarHeight-px(t, 16), px(t, 640))).Radius(0, 0, r, r).Background(k.PopWindow).Label(title).
			Shadow(0, 0, 0, hairline, k.Ink(.12)).Shadow(0, 24, 70, 0, k.Shade(.6)).Opacity(in).Translate(0, -14*(1-in)).
			Column().Padding(px(t, 20), px(t, 22), px(t, 16)).Gap(px(t, 14))
		ui.Column(c).Gap(px(t, 3)).Shrink(0).Children(func() {
			ui.Text(c, title).FontSize(px(t, fsSection)).FontWeight(700)
			if sub != "" {
				caption(c, sub)
			}
		})
		body()
		ui.Row(c.Key("buttons")).Justify(ui.End).Gap(px(t, sp2)).Shrink(0).Children(buttons)
	})
}

// sheetButton gives one of a sheet's buttons its least width.
func sheetButton(c *ui.Context, b ui.Element) ui.Element {
	return b.MinWidth(px(c.Theme(), 76)).Justify(ui.Center)
}

// labSheetUI is the text being edited.
type labSheetUI struct {
	id     string
	open   bool
	text   string
	filled string // the id text was filled for
	height float32
	motion sheetMotion
}

func (s *labSheetUI) edit(id string) { s.id, s.open, s.filled = id, true, "" }

// labTextSheet edits the text of state, nil while closed. save and restore take its id.
func labTextSheet(c *ui.Context, state *labSheetViewState, local *labSheetUI, save func(id, text string), restore func(id string)) {
	if state == nil {
		local.open, local.motion.shown = false, false
		return
	}
	if local.filled != state.ID {
		local.filled, local.text, local.height = state.ID, state.Text, 0
	}
	sheetFrame(c, "lab-sheet", &local.open, &local.motion, state.Title, state.Sub, 560, func() {
		sheetText(c, &local.text, state.Title, state.Placeholder, &local.height)
	}, func() {
		if state.CanRestore && sheetButton(c, ui.Button(c.Key("restore"), i18n.T("Restore Voxt’s version"))).Clicked() {
			local.open = false
			restore(state.ID)
		}
		if sheetButton(c, ui.Button(c.Key("cancel"), i18n.T("Cancel"))).Clicked() {
			local.open = false
		}
		if sheetButton(c, primaryButton(c.Key("save"), i18n.T("Save"))).Clicked() {
			local.open = false
			save(state.ID, local.text)
		}
	})
}

// sheetText is a sheet's text field, whose corner makes it taller: *height is
// what that came to, 0 for its own.
func sheetText(c *ui.Context, text *string, label, placeholder string, height *float32) {
	const least = 160
	t := c.Theme()
	k := tok(t)
	ui.Box(c.Key("field")).Shrink(1).MinHeight(px(t, 80)).Height(px(t, max(*height, least))).Children(func() {
		field := ui.TextAreaBase(c.Key("text"), text).Label(label).Placeholder(placeholder).AutoFocus().Fill().
			Font("monospace").FontSize(px(t, fsMono)).LineHeight(1.5).Padding(px(t, 10), px(t, 12)).Radius(px(t, radiusControl)).
			Background(k.Field).Border(hairline, k.Ink(.14))
		if field.Focused() {
			field.Shadow(0, 0, 0, 3, k.Accent.Alpha(.55))
		}
		corner := ui.Box(c.Key("taller")).Absolute().Right(px(t, 1)).Bottom(px(t, 1)).Size(px(t, 14), px(t, 14)).Cursor(ui.CursorResizeNS).Draw(func(p *ui.Painter, r ui.Rect) {
			var path ui.Path
			for _, d := range []float32{.35, .65} {
				path.MoveTo(r.X+r.W*d, r.Y+r.H*.85).LineTo(r.X+r.W*.85, r.Y+r.H*d)
			}
			p.StrokePath(&path, 1, k.Text3)
		})
		if _, dy, ok := corner.Dragged(); ok {
			*height = max(max(*height, least)+dy/px(t, 1), least)
		}
	})
}
