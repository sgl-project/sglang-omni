package main

// MyGo's controls at the main window's sizes (24 high at 100 %), the
// window's top bar, and settings grouped in one card.

import (
	"runtime"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// controlSpacing is the theme's Spacing: buttons, menus and fields come out 24 high, segments 20.
const controlSpacing = 2.5

// textLine is the line height of a page's text; controlLine that of a button or chip, which their size counts on.
const (
	textLine    = 1.42
	controlLine = 1.21
)

// spaced builds one control at another Spacing, for those whose size is only a multiple of it.
func spaced(c *ui.Context, spacing float32, build func() ui.Element) ui.Element {
	t := c.Theme()
	th := *t
	th.Spacing = px(t, spacing)
	c.SetTheme(&th)
	e := build()
	c.SetTheme(t)
	return e
}

// toggle is a switch, 32×19.
func toggle(c *ui.Context, on *bool) ui.Element {
	t := c.Theme()
	k := tok(t)
	sw := ui.SwitchBase(c, on).Size(px(t, 32), px(t, 19)).Radius(px(t, 9.5)).Shrink(0)
	target := float32(0)
	if *on {
		target = 1
	}
	at := sw.Animate("knob", target, 180*time.Millisecond)
	sw.Background(k.Ink(.16).Mix(k.Accent, at))
	return sw.Draw(func(p *ui.Painter, r ui.Rect) {
		in := px(t, 2)
		d := r.H - 2*in
		knob := ui.Rect{X: r.X + in + at*(r.W-r.H), Y: r.Y + in, W: d, H: d}
		p.Shadow(knob, d/2, 0, 1, 2, 0, k.Shade(.35))
		p.Fill(knob, ui.RGB(255, 255, 255), d/2)
	})
}

// checkbox is ui.Checkbox with a 14 box.
func checkbox(c *ui.Context, on *bool, label string) ui.Element {
	return spaced(c, 3.5, func() ui.Element { return ui.Checkbox(c, on, label) })
}

// modal is ui.Modal with 20 around its content.
func modal(c *ui.Context, open *bool, fn func()) ui.Element {
	t := c.Theme()
	return spaced(c, 4, func() ui.Element {
		return ui.Modal(c, open, func() {
			c.SetTheme(t)
			fn()
		})
	})
}

// headerNav is the way back in the top bar of a page opened from another, title: set each frame by the shell, back nil on the sidebar's own pages.
var headerNav struct {
	title string
	back  func()
}

// topBar is a page's title bar, which drags the window: the way back (headerNav), the title and what the page is for (sub, "" for none), and on the right what trailing builds.
func topBar(c *ui.Context, title, sub string, trailing func()) {
	topBarWithMark(c, title, sub, nil, trailing)
}
func topBarWithMark(c *ui.Context, title, sub string, mark, trailing func()) {
	t := c.Theme()
	k := tok(t)
	bar := ui.Row(c).MinHeight(titleBarHeight).Shrink(0).AlignItems(ui.Center).Padding(0, px(t, sp4), 0, px(t, sp5)+headerInset).Gap(px(t, sp2)).DragWindow()
	if runtime.GOOS == "windows" {
		// Long toolbars can need another line with the wide sidebar or larger text.
		bar.Wrap().Justify(ui.End).PaddingY(px(t, sp1))
	} else {
		bar.Height(titleBarHeight)
	}
	bar.Children(func() {
		if headerNav.back != nil {
			label := i18n.T("Back to %s", headerNav.title)
			b := ghostBase(c.Key("top-back")).Height(px(t, 24)).Padding(0, px(t, 6), 0, px(t, 2)).Gap(px(t, 2)).AlignItems(ui.Center).
				MaxWidth(px(t, 180)).Shrink(0).Label(label).Tooltip(label)
			b.Children(func() {
				ui.Icon(c, icons.AltArrowLeft.Linear).Size(px(t, 16), px(t, 16)).TextColor(k.Text70).Shrink(0)
				ui.Text(c, headerNav.title).TextColor(k.Text70).SingleLine().Ellipsis("…").MinWidth(0)
			})
			if b.Clicked() {
				headerNav.back()
			}
		}
		ui.Row(c).Grow(1).Basis(0).MinWidth(px(t, 60)).Gap(px(t, 10)).AlignItems(ui.Center).Children(func() {
			if mark != nil {
				mark()
			}
			barTitle(c, title)
			if sub != "" {
				// Down to the title's baseline. It gives way before the title does.
				truncText(c, sub).Grow(1).Basis(0).FontSize(px(t, fsCaption)).TextColor(k.Text2).Padding(px(t, 2), 0, 0, 0)
			}
		})
		if trailing != nil {
			trailing()
		}
	})
	ui.Box(c).Height(1).Shrink(0).BorderWidth(hairline, 0, 0, 0).BorderColor(k.Line)
}

// barTitle is a page's name in its title bar.
// Note (Jiaxin Deng): Chinese fonts stop at a lighter bold than Latin ones, so a Chinese name is drawn twice, half a point apart.
func barTitle(c *ui.Context, title string) {
	t := c.Theme()
	k := tok(t)
	name := func() ui.Element {
		return ui.Text(c, title).FontSize(px(t, fsSection)).FontWeight(700).TextColor(k.Text.Over(k.Bg)).SingleLine().Ellipsis("…").MinWidth(0)
	}
	if !strings.ContainsFunc(title, wideRune) {
		name()
		return
	}
	ui.Row(c).MinWidth(0).Children(func() {
		name()
		name().Absolute().Left(px(t, .5)).Right(-px(t, .5)).Top(0).Role(ui.RoleNone)
	})
}

// tabs are a page's views as pills; it reports a change of *at.
func tabs(c *ui.Context, key, label string, at *int, names ...string) bool {
	t := c.Theme()
	k := tok(t)
	was := *at
	ui.Row(c.Key(key)).Gap(px(t, 2)).Role(ui.RoleTabList).Label(label).Shrink(0).Children(func() {
		for i, name := range names {
			tab := ui.ButtonBase(c.Key(i)).Height(px(t, 22)).Padding(0, px(t, 10)).Radius(px(t, radiusControl)).Role(ui.RoleTab).Selected(*at == i).Label(name)
			color := k.Text70
			if *at == i {
				tab.Background(k.Pressed)
				color = k.Ink(1)
			} else if tab.Hovered() {
				color = k.Ink(1)
			}
			tab.Children(func() { ui.Text(c, name).FontSize(px(t, 12.5)).TextColor(color).SingleLine() })
			if tab.Clicked() {
				*at = i
			}
		}
	})
	return *at != was
}

// listTitle heads one of several cards of a list: "Today".
func listTitle(c *ui.Context, title string) ui.Element {
	t := c.Theme()
	return caption(c, title).TextColor(tok(t).Text2).FontSize(px(t, fsBody)).FontWeight(600).SingleLine().Padding(0, px(t, sp1), px(t, 5))
}

// topSearch is the top bar's search field.
func topSearch(c *ui.Context, key string, value *string, placeholder string) ui.Element {
	return searchField(c, key, value, placeholder, px(c.Theme(), 190))
}

// groupRows counts the rows of the settingGroup being built, -1 outside one.
var groupRows = -1

// settingGroup is settings in one card, a hairline between them, under title ("" for none). A search that matches the title shows all of them; one that leaves no row takes the title away too.
func settingGroup(c *ui.Context, title string, rows func()) {
	settingGroupBy(c, title, nil, rows)
}

// settingGroupBy is settingGroup with trailing at the right of its title.
func settingGroupBy(c *ui.Context, title string, trailing, rows func()) {
	t := c.Theme()
	saved := groupRows
	box := ui.Column(c).Shrink(0)
	box.Children(func() {
		if title != "" {
			groupTitle(c, title, trailing)
		}
		groupRows = 0
		query := settingsSearchQuery
		if title != "" && settingsSearchShows(title) {
			settingsSearchQuery = "" // its title matching shows the group whole
		}
		groupCard(c).Children(rows)
		settingsSearchQuery = query
	})
	if groupRows == 0 {
		box.Invisible().Height(0).Margin(0, 0, -px(t, groupGap), 0)
	}
	groupRows = saved
}

// groupGap is the room between two groups of settings.
const groupGap = 18

// groupTitle heads a card: what it holds, and trailing at the right.
func groupTitle(c *ui.Context, title string, trailing func()) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Margin(0, 0, px(t, 6), px(t, 2)).Children(func() {
		settingsName(c, title).FontWeight(600).TextColor(tok(t).Text2).SingleLine().Ellipsis("…").MinWidth(0)
		if trailing != nil {
			ui.Spacer(c)
			ui.Row(c).FontWeight(600).AlignItems(ui.Center).Gap(px(t, sp1)).Margin(0, -px(t, 4), 0, 0).Children(trailing)
		}
	})
}

// groupCard is the card that a group's rows fill to its edges.
func groupCard(c *ui.Context) ui.Element { return card(c).Padding(0).Gap(0).Clip() }

// A row of a card is at least rowH high.
const (
	rowH    = 40
	rowPadY = 8
	rowPadX = 12
)

// rowText is the text of a card's row, its title over a note.
func rowText(c *ui.Context) ui.Element { return ui.Column(c).Justify(ui.Center).MinWidth(0) }

// groupNote is a line under a card, for all of its rows. The column that holds both has a gap of sp2.
func groupNote(c *ui.Context, text string) {
	t := c.Theme()
	caption(c, text).TextColor(tok(t).Text3).Padding(0, px(t, sp1))
}

// inGroup gives row a group's padding, and the hairline over every row but the first. Outside a group it leaves row as it is.
func inGroup(c *ui.Context, row ui.Element) ui.Element {
	if groupRows < 0 {
		return row
	}
	t := c.Theme()
	row.Padding(px(t, rowPadY), px(t, rowPadX)).MinHeight(px(t, rowH))
	if groupRows > 0 {
		row.BorderWidth(hairline, 0, 0, 0).BorderColor(tok(t).Line)
	}
	groupRows++
	return row
}

// groupBlock is a part of a group that is not a setting: a list, a note, a picker.
func groupBlock(c *ui.Context, fn func()) ui.Element {
	t := c.Theme()
	return inGroup(c, ui.Column(c).Gap(px(t, sp2)).Justify(ui.Center)).Children(func() {
		saved := groupRows
		groupRows = -1 // what fn builds pads itself
		fn()
		groupRows = saved
	})
}

// shortHelp is the most help that shows under a setting's name; a longer one waits behind its ⓘ.
const shortHelp = 96

func splitHelp(desc string) (under, tip string) {
	if utf8.RuneCountInString(desc) <= shortHelp {
		return desc, ""
	}
	return "", desc
}
