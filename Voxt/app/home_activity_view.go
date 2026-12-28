package main

// Home's activity calendar: the days Voxt gave a result, as squares by
// week (a column a week, Sunday on top) over half a year, shaded by how
// many results each day had. The arrows page through earlier halves.

import (
	"strconv"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

const (
	activityCell       = 12 // the calendar's squares: the B layout's first size, and the share card's
	activityLegendCell = 10 // the legend's squares
	activityGap        = 4  // a third of a square: each day reads apart
	activityRadius     = 3
	// activityEmpty is a day without results: the accent, faint, so the
	// calendar keeps to the theme's color rather than a gray of its own.
	activityEmpty = 0.1
	activityDayW  = 22 // the weekdays' column, as wide as an arrow
	activityRowH  = 22 // the legend's row, as tall as the months' (an arrow)
	// A week's days light up in activityLight, each week activityStagger
	// after the one before it: all of them within half a second.
	activityLight   = 180 * time.Millisecond
	activityStagger = 12 * time.Millisecond
)

func homeActivitySection(c *ui.Context, state *homeViewState, actions homeActions) {
	t := c.Theme()
	if state.Insights == nil {
		return // the log is on its way
	}
	ui.Row(c.Key("activity-title")).AlignItems(ui.Center).Children(func() {
		sectionTitleText(c, i18n.T("Activity"))
		ui.Spacer(c)
		if shareSparkleButton(c.Key("home-share"), i18n.T("Share")) {
			actions.openInsightsShare()
		}
	})
	if !state.KeepHistory {
		caption(c, i18n.T("History is off, so nothing is counted."))
		return
	}
	// Keep the header in view when scrolled to the bottom of a short window.
	_, height := c.Size()
	available := height - titleBarHeight - px(t, 40+sp4+44)
	if available >= insightsCardH || height <= 0 {
		homeInsights(c, state)
		return
	}
	scale := max(float32(.5), available/insightsCardH)
	slot := ui.Box(c.Key("overview-fit")).FillWidth().Shrink(0).Height(insightsCardH * scale)
	width := slot.Bounds().W
	if width <= 0 {
		width = insightsCardW
	}
	slot.Children(func() {
		ui.Box(c.Key("overview-face")).Absolute().Left(0).Top(0).Size(width/scale, insightsCardH).
			TransformOrigin(0, 0).Scale(scale, scale).Children(func() { homeInsights(c, state) })
	})
}

// homeActivityCalendar is the calendar under its legend.
func homeActivityCalendar(c *ui.Context, act *homeActivityViewState, actions homeActions) {
	t := c.Theme()
	k := tok(t)
	// Compact, as legends are: the squares almost touch, the words close by.
	// Lifted a little off the squares; the translation leaves the layout,
	// and so the middle line, as it is.
	ui.Row(c.Key("activity-legend")).Height(px(t, activityRowH)).Gap(px(t, 6)).AlignItems(ui.Center).Translate(0, -px(t, 3)).Children(func() {
		ui.Text(c, i18n.T("Less often")).FontSize(px(t, fsMicro)).TextColor(k.Text2).SingleLine()
		ui.Row(c.Key("legend-squares")).Gap(px(t, 3)).Children(func() {
			for level := 1; level <= act.Levels; level++ {
				activitySquare(c.Key("legend-"+strconv.Itoa(level)), level, false, 1).Size(px(t, activityLegendCell), px(t, activityLegendCell))
			}
		})
		ui.Text(c, i18n.T("More often")).FontSize(px(t, fsMicro)).TextColor(k.Text2).SingleLine()
	})
	homeActivityGrid(c, act, actions)
}

// homeActivityNumbers is the four usage numbers below the calendar, in
// small cards with their values on one baseline.
func homeActivityNumbers(c *ui.Context, stats []homeActivityStatViewState, actions homeActions) {
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("activity-numbers")).Gap(px(t, sp2)).Children(func() {
		for index, stat := range stats {
			card(c.Key(index)).Grow(1).Basis(0).MinWidth(0).Padding(px(t, sp2), px(t, sp3)).Gap(px(t, 2)).Label(stat.Value + " " + stat.Label).Children(func() {
				// Keep the same line height when CJK glyphs use a fallback font.
				ui.Text(c, stat.Value).FontSize(px(t, fsTitle)).FontWeight(600).TextColor(k.Text).FontFeatures("tnum").SingleLine().LineHeight(1.4).MinWidth(0).Ellipsis("…")
				if index == 1 {
					ghostBase(c.Key("stats-range")).Label(stat.Label).Gap(px(t, 3)).AlignSelf(ui.Start).Margin(-1, 0).Children(func() {
						ui.Text(c, stat.Label).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().MinWidth(0).Ellipsis("…")
						ui.Icon(c, icons.AltArrowDown.Linear).Size(px(t, 12), px(t, 12)).TextColor(k.Text3).Shrink(0)
					}).Menu(func(menu *ui.Menu) {
						for _, p := range []struct{ id, label string }{{"1d", i18n.T("1 day")}, {"1w", i18n.T("Last week")}, {"", i18n.T("30 days")}, {"1y", i18n.T("Last year")}, {"all", i18n.T("All time")}} {
							if menu.Item(p.label).Checked(p.id == stat.Period).Chosen() {
								actions.setHomeStatsRange(p.id)
							}
						}
					})
					return
				}
				ui.Text(c, stat.Label).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().MinWidth(0).Ellipsis("…")
			})
		}
	})
}

// homeActivityGrid is a row a weekday (its name, then that day of each
// week), and the months under the weeks they start in. Squares keep their
// size; a wider card shows more of the weeks in act. When it appears, the
// days with results light up a week after another, from left to right.
func homeActivityGrid(c *ui.Context, act *homeActivityViewState, actions homeActions) {
	t := c.Theme()
	k := tok(t)
	gap := px(t, activityGap)
	grid := ui.Column(c.Key("activity-grid")).Gap(gap).MinWidth(0)
	weeks := homeActivityVisibleWeeks(c, act, grid.Bounds().W)
	start := len(act.Weeks) - len(weeks)
	tl := grid.Timeline("light", ui.TimelineOptions{})
	lit := make([]float32, len(weeks))
	for week := range lit {
		lit[week] = tl.Tween(ui.Tween{From: 0, To: 1, Duration: activityLight, Ease: ui.EaseOut}, ui.AtTime(time.Duration(week)*activityStagger))
	}
	grid.Children(func() {
		for weekday, name := range act.Weekdays {
			ui.Row(c.Key("weekday-" + strconv.Itoa(weekday))).Gap(gap).AlignItems(ui.Center).Justify(ui.SpaceBetween).Children(func() {
				text := ""
				if weekday%2 == 1 { // every other day, as calendars do
					text = name
				}
				ui.Text(c, text).FontSize(px(t, fsMicro)).TextColor(k.Text3).SingleLine().Width(px(t, activityDayW)).Shrink(0)
				for week, days := range weeks {
					day := days[weekday]
					square := activitySquare(c.Key(strconv.Itoa(week)), day.Level, day.Future, lit[week]).Size(px(t, activityCell), px(t, activityCell)).Shrink(0)
					if !day.Future {
						square.Label(day.Date + " " + day.summary())
						activityTip(c, square, day)
					}
				}
			})
		}
		// The months, each under the week its first day is in. The arrows
		// overlay the ends: they page the calendar without taking room from
		// the weeks, whose cells stay aligned with the weekdays above.
		ui.Box(c.Key("activity-months")).Height(px(t, activityRowH)).Children(func() {
			ui.Row(c.Key("activity-month-weeks")).Absolute().Left(px(t, activityDayW) + gap).Right(0).
				Height(px(t, activityRowH)).AlignItems(ui.Center).Justify(ui.SpaceBetween).Gap(gap).Children(func() {
				labels := map[int]string{}
				last := -3
				for _, month := range act.Months {
					week := month.Week - start
					if week >= 0 && week < len(weeks) && week-last >= 3 { // not over the last label
						labels[week], last = month.Label, week
					}
				}
				for week := range weeks {
					ui.Box(c.Key(strconv.Itoa(week))).Width(px(t, activityCell)).Shrink(0).Children(func() {
						if label := labels[week]; label != "" {
							ui.Text(c, label).FontSize(px(t, fsMicro)).TextColor(k.Text3).SingleLine().Width(px(t, 40)).Absolute().Left(0).Top(px(t, -7))
						}
					})
				}
			})
			ui.Box(c.Key("activity-back-slot")).Absolute().Left(0).Top(0).Children(func() {
				if activityArrow(c.Key("activity-back"), icons.AltArrowLeft, i18n.T("Earlier weeks"), homeActivityCanBack(act, start)) {
					actions.activityBack(len(weeks))
				}
			})
			ui.Box(c.Key("activity-forward-slot")).Absolute().Right(0).Top(0).Children(func() {
				if activityArrow(c.Key("activity-forward"), icons.AltArrowRight, i18n.T("Later weeks"), act.CanForward) {
					actions.activityForward(len(weeks))
				}
			})
		})
	})
}

// homeActivityVisibleWeeks returns the most recent weeks that fit width at
// the fixed cell size. act holds a wider window than the viewport, so a resize
// reveals more history instead of stretching the squares.
func homeActivityVisibleWeeks(c *ui.Context, act *homeActivityViewState, width float32) [][7]homeActivityDayViewState {
	t := c.Theme()
	cell, gap, day := px(t, activityCell), px(t, activityGap), px(t, activityDayW)
	count := homeActivityMinWeeks
	if width > 0 {
		count = max(homeActivityMinWeeks, int((width-day)/(cell+gap)))
	}
	count = min(count, len(act.Weeks))
	return act.Weeks[len(act.Weeks)-count:]
}

// homeActivityCanBack reports whether days precede the first visible week,
// including weeks in the state's wider data window.
func homeActivityCanBack(act *homeActivityViewState, start int) bool {
	if act.CanBack {
		return true
	}
	for _, days := range act.Weeks[:start] {
		for _, day := range days {
			if day.Level > 0 {
				return true
			}
		}
	}
	return false
}

// activitySquare is a day's square at level (0: none), sized by its
// caller; a future day's is an outline. A day with results shows its
// color lit fraction (0 to 1) over an empty square's.
func activitySquare(c *ui.Context, level int, future bool, lit float32) ui.Element {
	t := c.Theme()
	k := tok(t)
	square := ui.Box(c).Radius(px(t, activityRadius)).Shrink(0)
	switch {
	case future:
		square.Border(1, k.Accent.Alpha(2*activityEmpty))
	case level == 0:
		square.Background(k.Accent.Alpha(activityEmpty))
	default:
		square.Background(k.Accent.Alpha(activityEmpty)).Children(func() {
			ui.Box(c).Fill().Radius(px(t, activityRadius)).Background(k.Accent.Alpha(0.25 + 0.25*float32(level-1))).Opacity(lit)
		})
	}
	return square
}

// activityTip is a square's tooltip: its day, results and characters.
func activityTip(c *ui.Context, square ui.Element, day homeActivityDayViewState) {
	t := c.Theme()
	ui.TooltipBase(c, square, func(tip ui.Element) {
		tip.Padding(px(t, 6), px(t, 10)).Radius(px(t, 6)).Background(t.Inverse).Gap(px(t, 2)).
			Shadow(0, 2, 8, 0, ui.RGBA(0, 0, 0, 0.2))
		tip.AttachTo(square, ui.AnchorTop, ui.AnchorBottom).Margin(0, 0, px(t, 6), 0)
		tip.Children(func() {
			ui.Text(c, day.Date).FontSize(px(t, fsCaption)).TextColor(t.InverseText.Alpha(0.6)).SingleLine()
			ui.Text(c, day.summary()).FontSize(px(t, fsCaption)).TextColor(t.InverseText).SingleLine()
		})
	})
}

// activityArrow is a small icon button that pages the calendar. With no
// page that way it leaves its room empty, so the months stay in place.
func activityArrow(c *ui.Context, ic icons.Icon, label string, enabled bool) bool {
	t := c.Theme()
	k := tok(t)
	if !enabled {
		ui.Box(c).Size(px(t, 22), px(t, 22)).Shrink(0)
		return false
	}
	return ghostBase(c).Size(px(t, 22), px(t, 22)).Shrink(0).Center().Label(label).Tooltip(label).Children(func() {
		ui.Icon(c, ic.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text2)
	}).Clicked()
}
