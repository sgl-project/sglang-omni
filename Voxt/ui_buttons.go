package main

// The kit's buttons by rank (ui_kit.go): primary, record, secondary and
// ghost buttons, menus that drop down, icon buttons and toggles, the "⋯"
// menu, and the play buttons.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// ---- Buttons by rank ----

// labelIcon is the size of an icon beside a button's label: no taller than
// the label's line (13 pt is a 15.3 DIP line on the Mac), so a button with
// an icon stands as tall as one without.
func labelIcon(t *ui.Theme) float32 { return t.FontSize * 1.15 }

// primaryButton is the view's one core action (Generate, Export, Start):
// MyGo's primary button in ink, near-black (near-white in the dark).
//
//	if primaryButton(c.Key("generate"), i18n.T("Generate")).Disabled(!ok).Clicked() { … }
func primaryButton(c *ui.Context, label string) ui.Element {
	t := c.Theme()
	c.SetTheme(inkTheme(t))
	b := ui.PrimaryButton(c, label).Border(1, ui.Color{}) // as tall as ui.Button, which has a hairline
	c.SetTheme(t)
	return b
}

// primaryIconButton is primaryButton with an icon before its label.
func primaryIconButton(c *ui.Context, ic icons.Icon, label string) ui.Element {
	t := c.Theme()
	c.SetTheme(inkTheme(t))
	b := ui.PrimaryButton(c, "").Border(1, ui.Color{}) // as tall as ui.Button
	b.Children(func() {
		ui.Icon(c, ic.Linear).Size(labelIcon(t), labelIcon(t))
		ui.Text(c, label).SingleLine()
	})
	c.SetTheme(t)
	return b
}

// recordButton is a record or destructive action (Record, Stop
// recording, Erase…): MyGo's primary button in the red-orange.
func recordButton(c *ui.Context, label string) ui.Element {
	t := c.Theme()
	k := tok(t)
	rec := *t
	rec.Accent, rec.AccentText = k.Record, ui.Hex("#ffffff")
	rec.AccentHover, rec.AccentPressed = k.Record.Mix(ui.Hex("#000000"), 0.1), k.Record.Mix(ui.Hex("#000000"), 0.2)
	c.SetTheme(&rec)
	b := ui.PrimaryButton(c, label).Border(1, ui.Color{}) // as tall as ui.Button
	c.SetTheme(t)
	return b
}

// secondaryIconButton is a secondary button (ui.Button's look) with an
// icon before its label.
func secondaryIconButton(c *ui.Context, ic icons.Icon, label string) ui.Element {
	t := c.Theme()
	b := ui.Button(c, "")
	b.Children(func() {
		ui.Icon(c, ic.Linear).Size(labelIcon(t), labelIcon(t))
		ui.Text(c, label).SingleLine()
	})
	return b
}

// ghostButton is a quiet action: no face until the pointer is on it.
func ghostButton(c *ui.Context, label string) ui.Element {
	t := c.Theme()
	b := ghostBase(c).Padding(t.Space(1.5), t.Space(2.5))
	b.Children(func() { ui.Text(c, label).SingleLine() })
	return b
}

// ghostIconButton is a ghost button with an icon before its label.
func ghostIconButton(c *ui.Context, ic icons.Icon, label string) ui.Element {
	return ghostIconButtonSized(c, ic, label, labelIcon(c.Theme()))
}

// ghostIconButtonSized is ghostIconButton with its icon at size: smaller
// for glyphs that fill their box (Play, Stop).
func ghostIconButtonSized(c *ui.Context, ic icons.Icon, label string, size float32) ui.Element {
	t := c.Theme()
	b := ghostBase(c).Padding(t.Space(1.5), t.Space(2.5)).Gap(t.Space(1.5))
	b.Children(func() {
		ui.Icon(c, ic.Linear).Size(size, size).TextColor(tok(t).Text2)
		ui.Text(c, label).SingleLine()
	})
	return b
}

// dropButton is a ghost button that opens a menu or a popover: its icon,
// its label and a chevron. Its label names it.
func dropButton(c *ui.Context, ic icons.Icon, label string) ui.Element {
	t := c.Theme()
	k := tok(t)
	b := ghostBase(c).Padding(t.Space(1.5), t.Space(2)).Gap(t.Space(1.5)).Label(label).MinWidth(0).Shrink(1)
	b.Children(func() {
		ui.Icon(c, ic.Linear).Size(labelIcon(t), labelIcon(t)).TextColor(k.Text2)
		ui.Text(c, label).SingleLine().Ellipsis("…").MinWidth(0)
		ui.Icon(c, icons.AltArrowDown.Linear).Size(px(t, 12), px(t, 12)).TextColor(k.Text3)
	})
	return b
}

// quietButton is a small ghost action with an icon and a label, sized
// to sit inside a row or title line without changing its height.
func quietButton(c *ui.Context, ic icons.Icon, label string) ui.Element {
	t := c.Theme()
	k := tok(t)
	b := ghostBase(c).Padding(px(t, 4), px(t, 10), px(t, 4), px(t, 8)).Gap(px(t, sp1)).AlignItems(ui.Center).Label(label).Shrink(0)
	b.Children(func() {
		ui.Icon(c, ic.Linear).Size(px(t, 12), px(t, 12)).TextColor(k.Text3)
		ui.Text(c, label).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine()
	})
	return b
}

// ghostBase is the face of ghost and icon buttons.
func ghostBase(c *ui.Context) ui.Element {
	t := c.Theme()
	k := tok(t)
	// A clear hairline: ghost buttons stand as tall as ui.Button (which
	// has a visible one) and line up beside it.
	b := ui.ButtonBase(c).Radius(px(t, radiusControl)).TextColor(k.Text).Border(1, ui.Color{})
	switch {
	case b.Pressed():
		b.Background(k.Pressed)
	case b.Hovered():
		b.Background(k.Hover)
	}
	return b
}

// iconButton is a square ghost button showing only an icon; tip names it
// (for the tooltip, assistive technology and tests).
//
//	if iconButton(c.Key("close"), icons.Close, i18n.T("Close")).Clicked() { … }
func iconButton(c *ui.Context, ic icons.Icon, tip string) ui.Element {
	return iconButtonSized(c, ic, tip, 28, 16)
}

// iconButtonSized is iconButton in a box of size DIPs, its icon glyph
// DIPs: a smaller one sits in a row.
func iconButtonSized(c *ui.Context, ic icons.Icon, tip string, size, glyph float32) ui.Element {
	return iconButtonBase(c, ic, tip, size, glyph).Tooltip(tip)
}

// iconButtonBase builds iconButtonSized without attaching a default tooltip,
// for callers that place the tooltip themselves (such as the icon rail).
func iconButtonBase(c *ui.Context, ic icons.Icon, label string, size, glyph float32) ui.Element {
	t := c.Theme()
	b := ghostBase(c).Size(px(t, size), px(t, size)).Center().Label(label)
	b.Children(func() {
		col := tok(t).Text2
		if b.Hovered() {
			col = tok(t).Text
		}
		ui.Icon(c, ic.Linear).Size(px(t, glyph), px(t, glyph)).TextColor(col)
	})
	return b
}

// panelToggle is the header button that shows or hides a side panel
// (an inspector, a page's list): its icon (panel-left or
// panel-right, the side of the panel) on the pressed face while the
// panel shows.
func panelToggle(c *ui.Context, ic icons.Icon, shown bool, tip string) ui.Element {
	b := iconButton(c, ic, tip).Checked(shown)
	if shown {
		b.Background(tok(c.Theme()).Pressed)
	}
	return b
}

// moreMenu is the "⋯" overflow menu of a view, a card or a row: the
// secondary actions that do not need a button of their own.
//
//	moreMenu(c.Key("entry-more"), "", func(m *ui.Menu) {
//		if m.Item(i18n.T("Show in Finder")).Chosen() { … }
//	})
func moreMenu(c *ui.Context, tip string, build func(m *ui.Menu)) ui.Element {
	if tip == "" {
		tip = i18n.T("More actions")
	}
	return iconButton(c, icons.MenuDots, tip).Menu(build)
}
