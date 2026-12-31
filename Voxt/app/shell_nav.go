package main

// The sidebar's layouts (M7a): the full sidebar, resizable, whose width
// the settings remember, and the icon rail
// (Settings → Appearance, or the ‹ button) that keeps only the icons;
// until the user chooses, the rail shows while the window is narrow.

import (
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// navGroupGap is the room over a group of pages.
const navGroupGap = 8

// railWidth is the icon rail's width, DIPs at 100 %.
const railWidth = 52

const sidebarToggleWidth = 28

// navLocalUI is the sidebar's interface-local state: the choice, the
// rail's popover, what the view measures and the drag of the width.
type navLocalUI struct {
	nav         *string // the sidebar's choice (syncNav follows the router)
	noticesOpen *bool   // the rail's popover of notifications
	narrow      *bool   // the view writes it: the window is narrower than autoRailWidth

	rail       bool      // the layout this frame shows (sidebarFrame decides)
	sideW      float32   // the sidebar's width, DIPs at the theme's scale
	sideWScale float32   // the px factor sideW was computed at
	sideWAt    time.Time // when the user last resized it (saved after a pause)
}

// navIcon is a page's icon in the sidebar and the rail.
func navIcon(path string) icons.Icon {
	if path == settingsPath {
		return icons.Settings
	}
	if section(path) == settingsPath {
		id := strings.TrimPrefix(path, settingsPath+"/")
		return settingsSectionIcon(id)
	}
	for _, g := range navGroups {
		for _, p := range g.pages {
			if p.path == path {
				return p.icon
			}
		}
	}
	return icons.Settings
}

// sidebarFrame lays out the sidebar and the page: the rail, or the full
// sidebar beside a divider that resizes it.
func sidebarFrame(c *ui.Context, state *navViewState, notices []noticeViewState, update *sidebarUpdateViewState, actions navActions, noticeActs noticeActions, updateActs sidebarUpdateActions, local *navLocalUI, page func()) {
	t := c.Theme()
	k := tok(t)
	sidebarBg, background := k.Sidebar, k.Bg
	if state.Transparency > 0 {
		opacity := 1 - state.Transparency
		sidebarBg, background = sidebarBg.Alpha(opacity), background.Alpha(opacity)
	}
	headerInset = 0
	w, _ := c.Size()
	*local.narrow = w < px(t, autoRailWidth)
	// The layout: the user's choice, else the rail while the window is
	// narrow (the same rule as railMode, for the frame being laid out).
	rail := *local.narrow
	if state.RailChosen {
		rail = state.Rail
	}
	local.rail = rail
	if rail {
		sidebarInset = px(t, railWidth) + 1
		controlsRight := c.TitleBar().Left
		if controlsRight > 0 {
			toggleEnd := sidebarToggleLeft(t, controlsRight) + px(t, sidebarToggleWidth)
			headerInset = toggleEnd + px(t, sp2) - sidebarInset - px(t, sp5)
		}
		ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
			ui.Column(c).Width(sidebarInset).Shrink(0).Children(func() {
				if controlsRight > 0 {
					titleBarAboveRail(c, background)
				}
				ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
					ui.Column(c).Width(px(t, railWidth)).Shrink(0).Background(sidebarBg).Children(func() {
						if controlsRight == 0 {
							ui.Row(c).Height(titleBarHeight).Shrink(0).DragWindow().AlignItems(ui.End).Justify(ui.Center).Padding(0, 0, px(t, sp1), 0).Children(func() {
								showSidebarButton(c, actions)
							})
						}
						navRail(c, state, notices, update, actions, noticeActs, updateActs, local, sidebarBg)
					})
					ui.Box(c).Width(1).BorderWidth(0, 0, 0, hairline).BorderColor(k.Line)
				})
			})
			ui.Column(c).Grow(1).MinWidth(0).Background(background).Children(page)
			if controlsRight > 0 {
				ui.Row(c).Absolute().Left(sidebarToggleLeft(t, controlsRight)).Top(0).Height(titleBarHeight).AlignItems(ui.Center).Children(func() {
					showSidebarButton(c, actions)
				})
			}
		})
		return
	}
	*local.noticesOpen = false // the rail's popover
	scale := px(t, 1)
	if local.sideW == 0 || local.sideWScale != scale {
		w := state.SidebarWidth
		if w == 0 {
			w = sidebarWidth
		}
		local.sideW, local.sideWScale = px(t, float32(w)), scale
	}
	sidebarInset = local.sideW + 1
	split := ui.Split(c.Key("sidebar-split"), &local.sideW, func() {
		ui.Column(c).Fill().Background(sidebarBg).Children(func() { sidebar(c, state, notices, update, actions, noticeActs, updateActs, local, sidebarBg) })
	}, func() {
		ui.Column(c).Grow(1).MinWidth(0).Background(background).Children(page)
	}).Grow(1).MinHeight(0)
	// Keep the width in its bounds, and save it once the drag rests.
	lo, hi := px(t, float32(state.MinSidebarWidth)), px(t, float32(state.MaxSidebarWidth))
	if local.sideW < lo || local.sideW > hi {
		local.sideW = min(max(local.sideW, lo), hi)
	}
	if split.Changed() {
		local.sideWAt = time.Now()
		c.After(600 * time.Millisecond)
	}
	if !local.sideWAt.IsZero() && time.Since(local.sideWAt) >= 500*time.Millisecond {
		local.sideWAt = time.Time{}
		actions.sidebarWidthChanged(float64(local.sideW / scale))
	}
}

func titleBarAboveRail(c *ui.Context, background ui.Color) {
	ui.Box(c).Height(titleBarHeight).Shrink(0).Background(background).DragWindow()
	ui.Box(c).Height(1).Shrink(0).Background(background).BorderWidth(hairline, 0, 0, 0).BorderColor(tok(c.Theme()).Line)
}

func sidebarToggleLeft(t *ui.Theme, controlsRight float32) float32 {
	return controlsRight + px(t, sp2)
}

func sidebarToggle(c *ui.Context, tip string) ui.Element {
	return iconButtonSized(c, icons.SidebarMinimalistic, tip, sidebarToggleWidth, 16)
}

func showSidebarButton(c *ui.Context, actions navActions) {
	if sidebarToggle(c.Key("rail-off"), i18n.T("Show sidebar")).Clicked() {
		actions.setRail(false)
	}
}

// navRail is the sidebar as a column of icons; their titles show as
// tooltips, a badge as a dot.
func navRail(c *ui.Context, state *navViewState, notices []noticeViewState, update *sidebarUpdateViewState, actions navActions, noticeActs noticeActions, updateActs sidebarUpdateActions, local *navLocalUI, background ui.Color) {
	t := c.Theme()
	k := tok(t)
	// Spaced to hold every icon in the smallest window (680×440); a
	// shorter one scrolls the list, with a fade at its foot as the
	// sidebar's.
	ui.Column(c).AlignItems(ui.Center).Padding(px(t, 2), 0).Shrink(0).Children(func() {
		railButton(c, "rail-search", icons.Magnifer, k.Text70, i18n.T("Command palette"), withKeys(i18n.T("Command palette"), commandKey("K")), false, "", actions.openPalette)
	})
	ui.Column(c).Grow(1).MinHeight(0).Children(func() {
		ui.Scroll(c).Grow(1).MinHeight(0).Children(func() {
			ui.Column(c).AlignItems(ui.Center).Padding(px(t, 2), 0).Children(func() {
				for gi, g := range state.Groups {
					if gi > 0 {
						ui.Box(c).Height(1).Width(px(t, 20)).BorderWidth(hairline, 0, 0, 0).BorderColor(k.Line).Margin(px(t, 3), 0)
					}
					for _, p := range g.Pages {
						railItem(c, p, state, notices, actions, noticeActs, local)
					}
				}
			})
		})
		ui.Box(c).Absolute().Left(0).Right(0).Bottom(0).Height(px(t, 16)).Gradient(background.Alpha(0), background, 180).PassThrough()
	})
	ui.Column(c).AlignItems(ui.Center).Padding(px(t, 2), 0, px(t, sp2)).Shrink(0).Children(func() {
		for _, p := range state.Footer {
			railItem(c, p, state, notices, actions, noticeActs, local)
		}
	})
	if update != nil {
		ui.Column(c).AlignItems(ui.Center).Padding(px(t, sp1), 0, px(t, sp2), 0).Shrink(0).Children(func() {
			sidebarUpdateControl(c, update, updateActs, true)
		})
	}
}

// railItem is a page's icon in the rail. Settings' has a dot while there
// are notifications: then it opens them, with Settings under them
// (shell_notices.go).
func railItem(c *ui.Context, p navPageViewState, state *navViewState, notices []noticeViewState, actions navActions, noticeActs noticeActions, local *navLocalUI) {
	ic := navIcon(p.Path)
	tip := p.Title
	if p.Keys != "" {
		tip += " (" + i18n.Keys(p.Keys) + ")"
	}
	if p.Path != settingsPath {
		railButton(c, "rail"+p.Path, ic, tok(c.Theme()).Text70, p.Title, tip, p.Selected, p.Badge, func() { actions.navigate(p.Path) })
		return
	}
	tip, dot := withKeys(tip, commandKey(",")), ""
	if state.NoticesCount > 0 {
		tip = i18n.T("%s, %s", state.NoticesLabel, tip)
		dot = "notices"
	}
	b := railButton(c, "rail"+p.Path, ic, tok(c.Theme()).Text70, p.Title, tip, state.SettingsSelected || *local.noticesOpen, dot, func() {
		if state.NoticesCount > 0 {
			*local.noticesOpen = !*local.noticesOpen
			return
		}
		actions.navigate(settingsPath)
	})
	if state.NoticesCount == 0 {
		*local.noticesOpen = false
	}
	ui.Popover(c, b, local.noticesOpen, func() { noticePopover(c, notices, noticeActs) })
}

// railButton is a button of the rail: on the pressed face while
// selected, a dot for a badge.
func railButton(c *ui.Context, key string, ic icons.Icon, tint ui.Color, label, tip string, selected bool, badge string, click func()) ui.Element {
	t := c.Theme()
	k := tok(t)
	b := ui.ButtonBase(c.Key(key)).Size(px(t, 36), px(t, 30)).Radius(px(t, radiusControl)).Center().Label(label)
	tooltip(c, b, tip)
	switch {
	case selected:
		b.Background(k.Pressed)
	case b.Hovered():
		b.Background(k.Hover)
	}
	b.Children(func() {
		ui.Icon(c, ic.Get(selected)).Size(px(t, 18), px(t, 18)).TextColor(tint)
		if badge != "" {
			col := k.Live
			if badge == "notices" {
				col = k.Danger // notifications: a red dot
			}
			ui.Box(c).Absolute().Top(px(t, 4)).Right(px(t, 5)).Size(px(t, 7), px(t, 7)).Radius(px(t, 4)).Background(col)
		}
	})
	if b.Clicked() {
		click()
	}
	return b
}

func sidebar(c *ui.Context, state *navViewState, notices []noticeViewState, update *sidebarUpdateViewState, actions navActions, noticeActs noticeActions, updateActs sidebarUpdateActions, local *navLocalUI, background ui.Color) {
	t := c.Theme()
	k := tok(t)
	bar := ui.Row(c).Height(titleBarHeight).Shrink(0).DragWindow().AlignItems(ui.Center)
	if controlsRight := c.TitleBar().Left; controlsRight > 0 {
		bar.Justify(ui.Start).Padding(0, 0, 0, sidebarToggleLeft(t, controlsRight))
	} else {
		bar.Justify(ui.End).Padding(0, px(t, sp2), 0, 0)
	}
	bar.Children(func() {
		if sidebarToggle(c.Key("rail-on"), i18n.T("Show icons only")).Clicked() {
			actions.setRail(true)
		}
	})
	sidebarSearch(c, actions)
	// Settings' item is the chosen one while its dialog shows, over the
	// page, and the page's again once it closes.
	if state.SettingsSelected {
		*local.nav = settingsPath
		for _, group := range state.Groups {
			for _, page := range group.Pages {
				if page.Selected {
					*local.nav = page.Path
				}
			}
		}
	} else if section(*local.nav) == settingsPath {
		*local.nav = state.Current
	}
	// The list scrolls: a fade at its foot says there is more below.
	ui.Column(c).Grow(1).MinHeight(0).Children(func() {
		ui.Sidebar(c, local.nav, func() {
			for _, g := range state.Groups {
				items := func() {
					for _, p := range g.Pages {
						item := navItem(c, p.Path, p.Title, p.Path == *local.nav)
						if p.Badge != "" {
							item.Children(func() {
								ui.Text(c, p.Badge).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Shrink(0)
							})
						}
					}
				}
				if g.ID == "" {
					items()
					continue
				}
				ui.SidebarSection(c.Key("nav-"+g.ID), g.Title, nil, items).Margin(px(t, navGroupGap), 0, 0, 0)
			}
		}).Grow(1).MinHeight(0).Background(ui.Transparent).Padding(0, px(t, 10), px(t, sp2)).Label(i18n.T("Sections")).OnChange(func() {
			actions.navigate(*local.nav)
		})
		ui.Box(c).Absolute().Left(0).Right(0).Bottom(0).Height(px(t, 20)).Gradient(background.Alpha(0), background, 180).PassThrough()
	})
	if update != nil {
		ui.Column(c).Shrink(0).Padding(px(t, sp1), px(t, 10), px(t, sp2)).Children(func() {
			sidebarUpdateControl(c, update, updateActs, false)
		})
	}
	ui.Column(c).Shrink(0).Padding(px(t, sp1), px(t, 10), px(t, 10)).Gap(1).Children(func() {
		for _, p := range state.Footer {
			b := ui.ButtonBase(c.Key("footer"+p.Path)).Justify(ui.Start).Gap(px(t, sp2)).Padding(0, px(t, sp2)).Height(px(t, 26)).Radius(px(t, 6)).Label(p.Title)
			switch {
			case p.Path == settingsPath && state.SettingsSelected:
				b.Background(k.Pressed)
			case b.Hovered():
				b.Background(k.Hover)
			}
			b.Children(func() {
				ui.Icon(c, navIcon(p.Path).Get(p.Path == *local.nav)).Size(px(t, 16), px(t, 16)).TextColor(k.Text70)
				ui.Text(c, p.Title).TextColor(k.Ink(.86)).SingleLine().Ellipsis("…").MinWidth(0)
			})
			if b.Clicked() {
				actions.navigate(p.Path)
			}
		}
	})
	// The notifications, at the foot (shell_notices.go).
	if len(notices) > 0 {
		ui.Column(c).Shrink(0).Padding(px(t, sp1), px(t, 10), px(t, sp2)).Children(func() {
			noticeStack(c, notices, noticeActs)
		})
	}
}

// navItem is a row of the sidebar, and of Settings' column of sections.
func navItem(c *ui.Context, path, title string, selected bool) ui.Element {
	t := c.Theme()
	k := tok(t)
	// MyGo draws sidebar icons with Accent and AccentText.
	side := *t
	side.Accent = k.Text70
	side.AccentText = k.Text
	side.SurfaceHover, side.SurfacePressed = k.Hover, k.Pressed
	side.Spacing = px(t, 4)
	c.SetTheme(&side)
	item := ui.SidebarItem(c, path, navIcon(path).Get(selected), title).Padding(0, px(t, sp2)).Height(px(t, 26)).TextColor(k.Ink(.86))
	c.SetTheme(t)
	if selected {
		item.Background(k.Pressed).FontWeight(600)
	}
	return item
}

func labColor(t *ui.Theme) ui.Color {
	return tok(t).Lab
}

// sidebarSearch is the sidebar's search field: it opens the palette.
func sidebarSearch(c *ui.Context, actions navActions) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c).Shrink(0).Padding(0, px(t, 10), px(t, sp2)).Children(func() {
		b := ui.ButtonBase(c.Key("nav-search")).Height(px(t, 28)).Padding(0, px(t, sp2)).Gap(px(t, 6)).Radius(px(t, 7)).
			Background(k.Shade(.18)).Border(hairline, k.Fill).Justify(ui.Start).Label(i18n.T("Command palette"))
		if b.Hovered() {
			b.Background(k.Shade(.26))
		}
		b.Children(func() {
			ui.Icon(c, icons.Magnifer.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text2)
			ui.Text(c, i18n.T("Search")).TextColor(k.Text2).SingleLine().Grow(1).MinWidth(0)
			ui.Text(c, i18n.Keys("⌘K")).FontSize(px(t, fsMicro)).TextColor(k.Text3)
		})
		if b.Clicked() {
			actions.openPalette()
		}
	})
}
