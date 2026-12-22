package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type taskResultRow struct {
	id, title, detail string
	failed            bool
}

type taskResultActions interface {
	openTaskResult(string)
	dismissTaskResults()
	hoverTaskResult(bool)
	dragTaskResult(float32, float32)
	endTaskResultDrag() bool
}

func taskResultsContent(rows func() []taskResultRow, actions taskResultActions, style func() meetingOverlayFaceStyle) mygo.Content {
	return hudContent(func(c *ui.Context) { taskResultsView(c, rows(), actions, style()) })
}

func taskResultsView(c *ui.Context, rows []taskResultRow, actions taskResultActions, style meetingOverlayFaceStyle) {
	c.SetTheme(overlayTheme(style.palette, style.dark))
	defer c.Root().Background(ui.Transparent)
	if len(rows) == 0 {
		return
	}
	root := ui.Box(c.Key("results")).Fill().Padding(layout.Pad)
	over := root.Hovered()
	held, clicked := false, ""
	root.Children(func() {
		faceStyle(c, ui.Column(c), meetingAskRadius, style.alpha).Children(func() {
			for _, row := range rows {
				b := taskResultButton(c.Key(row.id), row)
				if dx, dy, down := b.Dragged(); down {
					held = true
					actions.dragTaskResult(dx, dy)
				}
				if b.Clicked() {
					clicked = row.id
				}
			}
		})
		if over {
			overlayCloseButton(c, i18n.T("Close"), true, actions.dismissTaskResults)
		}
	})
	actions.hoverTaskResult(over || held)
	if !held && !actions.endTaskResultDrag() && clicked != "" {
		actions.openTaskResult(clicked)
	}
}

func taskResultButton(c *ui.Context, row taskResultRow) ui.Element {
	k := tok(c.Theme())
	status, icon, color := i18n.T("Task completed"), icons.CheckCircle, k.Success
	if row.failed {
		status, icon, color = i18n.T("Task failed"), icons.DangerCircle, k.Danger
	}
	if row.title != "" {
		status += " · " + row.title
	}
	b := ui.ButtonBase(c).Height(meetingAskFaceH).Padding(0, meetingAskPadX).Label(status).Tooltip(i18n.T("Open task"))
	b.Children(func() {
		ui.Row(c).Fill().AlignItems(ui.Center).Gap(10).Children(func() {
			ui.Icon(c, icon.Bold).Size(22, 22).TextColor(color).Shrink(0)
			ui.Column(c).Grow(1).MinWidth(0).Gap(3).Children(func() {
				truncText(c, status).FontSize(13).FontWeight(600).TextColor(ovText(c))
				if row.detail != "" {
					ui.Text(c, row.detail).SingleLine().Ellipsis("…").MinWidth(0).FontSize(12).TextColor(ovText2(c))
				}
			})
			ui.Icon(c, icons.SquareArrowRightUp.Linear).Size(16, 16).TextColor(ovText2(c)).Shrink(0)
		})
	})
	return b
}
