package main

// The kit's layout (ui_kit.go): the page header, cards, collapsible
// sections, form rows, search and filter bars, empty states.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// ---- Layout ----

// headerInset is the room page titles leave on their left for the window
// controls: set each frame by sidebarFrame, non-zero beside the icon rail.
var headerInset float32

// sidebarInset is the room the main sidebar, or its rail, and the divider
// take beside the page; sidebarFrame sets it each frame.
var sidebarInset float32

// pageMaxW is the widest a page of one column (pageColumn) reads: wider,
// the column stays this wide in the middle of the page.
const pageMaxW = 760 + 2*pagePadX

// pagePadX is the room at each side of a page.
const pagePadX = 28

// widePageMaxW is the widest a page of lists and panes (History,
// Meetings, Notes, App enhancement) reads: wider, it stays this wide in
// the middle of the page (pageBody).
const widePageMaxW = 980 + 2*pagePadX

// pageBody is a wide page under its header: the page's width up to
// widePageMaxW, in the middle of a wider page. Give it children.
func pageBody(c *ui.Context) ui.Element {
	t := c.Theme()
	return ui.Column(c).FillWidth().MaxWidth(px(t, widePageMaxW)).AlignSelf(ui.Center).Grow(1).MinHeight(0)
}

// pageColumn is a page's one column of content, in its scroll view: the
// page's width up to pageMaxW, in the middle of a wider page, with the
// page's side padding. Give it a gap and children.
func pageColumn(c *ui.Context) ui.Element {
	t := c.Theme()
	return ui.Column(c).FillWidth().MaxWidth(px(t, pageMaxW)).AlignSelf(ui.Center).Padding(px(t, 22), px(t, pagePadX), px(t, 40)).Gap(px(t, groupGap))
}

// pageScrolls are where the pages' scroll views stand, by the page and the view's key, set by app.pages while it builds one. The router keeps them for the pages in its history, but not for the page Settings covers.
var pageScrolls struct {
	path string
	at   map[string]*ui.ScrollState
}

// pageScroll is a page's scroll view, which stands where it was when Settings closes.
func pageScroll(c *ui.Context, key string) ui.Element {
	scroll := ui.Scroll(c.Key(key))
	if pageScrolls.at == nil {
		return scroll
	}
	id := pageScrolls.path + " " + key
	if pageScrolls.at[id] == nil {
		pageScrolls.at[id] = &ui.ScrollState{}
	}
	return scroll.TrackScroll(pageScrolls.at[id])
}

// card is a card lying on the page (cardFace), radius 10. Give it children.
func card(c *ui.Context) ui.Element {
	t := c.Theme()
	return cardFace(t, ui.Column(c).Padding(px(t, sp4)).Gap(px(t, sp3)).Radius(px(t, radiusCard)), .035, .07)
}

// fillCard is a flat card on the subtle grey fill, without a border.
func fillCard(c *ui.Context) ui.Element {
	t := c.Theme()
	return ui.Column(c).Padding(px(t, sp4)).Gap(px(t, sp3)).Radius(px(t, radiusCard)).Background(tok(t).Subtle)
}

// formRow is a setting: its name over what it does (info, "" for none; a long one waits behind a ⓘ), and its control on the right.
func formRow(c *ui.Context, key, title, info string, control func()) {
	t := c.Theme()
	// The control goes under the name when both do not fit on a line.
	under, tip := splitHelp(info)
	inGroup(c, ui.Row(c.Key(key)).Wrap().GapX(px(t, sp3)).GapY(px(t, 6)).AlignItems(ui.Center)).Children(func() {
		settingText(c, title, tip, under).Grow(1).Basis(px(t, 160)).MinWidth(px(t, 120))
		ui.Row(c).Wrap().Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(1).MinWidth(0).Children(control)
	})
}

// fieldInfo is a labelled control with a ⓘ beside its label.
func fieldInfo(c *ui.Context, label, info string, control func()) {
	t := c.Theme()
	ui.Column(c).Gap(px(t, 6)).Children(func() {
		ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, label).MinWidth(0)
			if info != "" {
				infoTip(c, info)
			}
		})
		control()
	})
}

// searchField is a text input with a magnifier before its text. It is
// as wide as its row allows, up to maxW (0: no limit); the input is
// returned for Changed, Label…
func searchField(c *ui.Context, key string, value *string, placeholder string, maxW float32) ui.Element {
	t := c.Theme()
	var in ui.Element
	box := ui.Row(c.Key(key + "-box")).Grow(1).Shrink(1).Basis(0).MinWidth(px(t, 120)).AlignItems(ui.Stretch)
	if maxW > 0 {
		box.Grow(0).Basis(maxW)
	}
	box.Children(func() {
		in = ui.TextInput(c.Key(key), value).Placeholder(placeholder).Label(placeholder).Grow(1).MinWidth(0)
	})
	return in
}

// emptyState is a page's or a list's empty state, in the middle: an icon, a title, a line of text, and what actions builds under them, one primary button at most.
func emptyState(c *ui.Context, ic icons.Icon, title, body string, actions func()) ui.Element {
	t := c.Theme()
	k := tok(t)
	return ui.Column(c).Grow(1).Center().Padding(px(t, sp6)).Children(func() {
		ui.Column(c).FillWidth().MaxWidth(px(t, 420)).AlignItems(ui.Center).Gap(px(t, sp2)).Children(func() {
			ui.Icon(c, ic.Linear).Size(px(t, 32), px(t, 32)).TextColor(k.Text3)
			ui.Text(c, title).FontWeight(600).TextAlign(ui.Center)
			if body != "" {
				caption(c, body).TextAlign(ui.Center)
			}
			if actions != nil {
				ui.Column(c).FillWidth().Gap(px(t, sp3)).AlignItems(ui.Center).Margin(px(t, sp2), 0, 0).Children(actions)
			}
		})
	})
}
