package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	resultVisible = 3
	resultGap     = 8
	resultStride  = resultRowH + resultGap
	resultRowH    = 62
)

type taskResultScroll = ui.ScrollState

type taskResultRow struct {
	id, title, detail string
	failed, empty     bool
}

type taskResultActions interface {
	openTaskResult(string)
	dismissTaskResults()
	hoverTaskResult(bool)
	dragTaskResult(float32, float32)
	endTaskResultDrag() bool
}

func taskResultsContent(rows func() []taskResultRow, scroll *ui.ScrollState, actions taskResultActions, style func() meetingOverlayFaceStyle) mygo.Content {
	return hudContent(func(c *ui.Context) {
		style := style()
		scaledCardView(style.scale, func(c *ui.Context) {
			taskResultsView(c, rows(), actions, style, scroll)
		})(c)
	})
}

func taskResultsView(c *ui.Context, rows []taskResultRow, actions taskResultActions, style meetingOverlayFaceStyle, scroll *ui.ScrollState) {
	theme := sessionCardThemeWithBackground(style.palette, style.background, style.cardTint, style.dark, false, true)
	c.SetTheme(theme)
	defer c.Root().Background(ui.Transparent)
	if len(rows) == 0 {
		return
	}
	root := ui.Box(c.Key("results")).Fill().Padding(layout.Pad)
	over := root.Hovered()
	held, clicked := false, ""
	root.Children(func() {
		drag := func(el ui.Element) {
			if dx, dy, down := el.Dragged(); down {
				held = true
				actions.dragTaskResult(dx, dy)
			}
		}
		// Collapse the invisible scrollbar's hit area so the right edge also drags.
		ui.Scroll(c.Key("result-list")).Fill().TrackScroll(scroll).ScrollbarInsets(resultVisible*resultStride, 0, 0, 0).Children(func() {
			for i, row := range rows {
				if i > 0 {
					drag(ui.Box(c.Key("gap-" + row.id)).Height(resultGap).Shrink(0))
				}
				edge := resultEdge{
					top:    float32(i*resultStride) - scroll.Y,
					height: float32(len(rows)*resultStride-resultGap) - scroll.MaxY,
					above:  scroll.Y > 0, below: scroll.Y < scroll.MaxY,
				}
				b := taskResultButton(c.Key(row.id), row, style.alpha, edge)
				drag(b)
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

// Fade only edges with more content. The background fades to transparent
// desktop, while the two text lines fade independently as they cross it.
type resultEdge struct {
	top, height  float32
	above, below bool
}

const resultFade = 18

func (e resultEdge) opacity(y float32) float32 {
	d := float32(resultFade)
	if e.above {
		d = min(d, e.top+y)
	}
	if e.below {
		d = min(d, e.height-e.top-y)
	}
	return max(0, d/resultFade)
}

func (e resultEdge) background(b ui.Element, face ui.Color) {
	if e.top >= e.height || e.top+resultRowH <= 0 {
		return
	}
	start, end := max(0, -e.top), min(float32(resultRowH), e.height-e.top)
	if e.above && e.top < resultFade {
		end = min(end, resultFade-e.top)
	} else if e.below && e.top+resultRowH > e.height-resultFade {
		start = max(start, e.height-e.top-resultFade)
	} else {
		b.Background(face)
		return
	}
	b.LinearGradient(ui.LinearGradient{
		From: face.Alpha(e.opacity(start)), To: face.Alpha(e.opacity(end)),
		Angle: 180, Start: start / resultRowH, End: end / resultRowH,
	})
}

// Clear each line before the viewport clips the glyphs.
func (e resultEdge) ink(y float32) float32 {
	return max(0, (resultFade*e.opacity(y)-6)/(resultFade-6))
}

func taskResultButton(c *ui.Context, row taskResultRow, alpha float32, edge resultEdge) ui.Element {
	k := tok(c.Theme())
	status, icon, color := i18n.T("Task completed"), icons.CheckCircle, k.Success
	if row.empty {
		status, icon, color = i18n.T("No final reply"), icons.ChatRoundLine, k.Text2
	}
	if row.failed {
		status, icon, color = i18n.T("Task failed"), icons.DangerCircle, k.Danger
	}
	if row.title != "" {
		status += " · " + row.title
	}
	title := row.title
	if title == "" {
		title = status
	}
	b := ui.ButtonBase(c).Height(resultRowH).Shrink(0).Radius(14).Padding(0, 16).Label(status).Tooltip(i18n.T("Open task"))
	if b.Hovered() {
		alpha = min(1, alpha+.08)
	}
	edge.background(b, popAt(k, 1).Alpha(alpha))
	titleY := float32(resultRowH / 2)
	if row.detail != "" {
		titleY -= 10
	}
	b.Children(func() {
		ui.Row(c).Fill().AlignItems(ui.Center).Gap(10).Children(func() {
			ui.Icon(c, icon.Bold).Size(18, 18).TextColor(color.Alpha(edge.ink(resultRowH / 2))).Shrink(0)
			ui.Column(c).Grow(1).MinWidth(0).Gap(3).Children(func() {
				truncText(c, title).FontSize(14).FontWeight(600).TextColor(k.Text.Alpha(edge.ink(titleY)))
				if row.detail != "" {
					ui.Text(c, row.detail).SingleLine().Ellipsis("…").MinWidth(0).FontSize(13).TextColor(tok(c.Theme()).Text2.Alpha(edge.ink(titleY + 20)))
				}
			})
			if b.Hovered() {
				ui.Icon(c, icons.SquareArrowRightUp.Linear).Size(15, 15).TextColor(tok(c.Theme()).Text2.Alpha(edge.ink(resultRowH / 2))).Shrink(0)
			}
		})
	})
	return b
}
