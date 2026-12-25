package main

// Home's small calendar: the days Voxt gave a result, a column a week,
// Sunday on top, shaded by how many results each day had.

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	activityCell = 7
	activityGap  = 2
)

func homeActivityGrid(c *ui.Context, act *homeActivityViewState) {
	t := c.Theme()
	ui.Row(c.Key("activity-grid")).Gap(px(t, activityGap)).Shrink(0).Label(i18n.T("Days you used Voxt in the last five months")).Children(func() {
		for week, days := range act.Weeks {
			ui.Column(c.Key(week)).Gap(px(t, activityGap)).Children(func() {
				for weekday, day := range days {
					square := activitySquare(c.Key(strconv.Itoa(weekday)), day)
					if !day.Future {
						square.Label(day.Date + " " + day.summary())
						activityTip(c, square, day)
					}
				}
			})
		}
	})
}

// activitySquare is a day's square at its level; a day still to come has none.
func activitySquare(c *ui.Context, day homeActivityDayViewState) ui.Element {
	t := c.Theme()
	k := tok(t)
	square := ui.Box(c).Size(px(t, activityCell), px(t, activityCell)).Radius(px(t, 2)).Shrink(0)
	switch {
	case day.Future:
	case day.Level == 0:
		square.Background(k.Fill)
	case day.Level >= 4:
		square.Background(k.Live)
	default:
		square.Background(k.Accent.Alpha(0.25 + 0.25*float32(day.Level-1)))
	}
	return square
}

// activityTip is a square's tooltip: its day, results and characters.
func activityTip(c *ui.Context, square ui.Element, day homeActivityDayViewState) {
	t := c.Theme()
	k := tok(t)
	ui.TooltipBase(c, square, func(tip ui.Element) {
		tip.Padding(px(t, 6), px(t, 10)).Radius(px(t, 6)).Background(k.PopWindow).Gap(px(t, 2)).
			Border(hairline, k.PopLine).Shadow(0, 4, 14, 0, k.Shade(.4))
		tip.AttachTo(square, ui.AnchorTop, ui.AnchorBottom).Margin(0, 0, px(t, 6), 0)
		tip.Children(func() {
			ui.Text(c, day.Date).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine()
			ui.Text(c, day.summary()).FontSize(px(t, fsCaption)).TextColor(k.Ink(1)).SingleLine()
		})
	})
}
