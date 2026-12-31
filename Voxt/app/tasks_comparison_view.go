package main

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func developerTable(c *ui.Context, d *developerResult, k *tokens) {
	maxV := 0.
	for _, v := range d.series {
		maxV = max(maxV, v)
	}
	trend := d.trend && maxV > 0
	count := len(d.table) - 1
	limit := 8
	if trend {
		limit = 31
	}
	if count > limit {
		bar := ui.Row(c.Key("pages")).AlignItems(ui.Center).Gap(6)
		page := ui.Local(bar, d.raw, func() int { return 0 })
		start := *page * limit
		end := min(count, start+limit)
		bar.Children(func() {
			if ui.Button(c.Key("prev"), i18n.T("Previous rows")).Disabled(start == 0).Clicked() {
				*page--
			}
			ui.Text(c, i18n.T("Rows %d–%d of %d", start+1, end, count)).Grow(1).MinWidth(0).TextAlign(ui.Center).FontSize(12).TextColor(k.Text2)
			if ui.Button(c.Key("next"), i18n.T("Next rows")).Disabled(end == count).Clicked() {
				*page++
			}
		})
		part := *d
		part.table = append([][]string{d.table[0]}, d.table[1+start:1+end]...)
		if len(d.series) > 0 {
			part.series = d.series[start:end]
		}
		d = &part
	}
	if trend {
		developerTrend(c, d, k, maxV)
		return
	}
	scroll := ui.ScrollHorizontal(c.Key("columns")).MinWidth(0).Padding(0, 0, 8, 0)
	width := max(float32(88), scroll.Bounds().W/float32(len(d.table[0])))
	if scroll.Bounds().W > 0 && width*float32(len(d.table[0])) > scroll.Bounds().W+1 {
		ui.Text(c, i18n.T("Scroll sideways for more columns")).FontSize(11).TextColor(k.Text2)
	}
	scroll.Children(func() {
		ui.Column(c).Children(func() {
			for i, row := range d.table {
				if i > 0 {
					ui.Box(c).Height(1).Background(k.Line)
				}
				ui.Row(c.Key(i)).Padding(6, 0).AlignItems(ui.Center).Children(func() {
					for j, value := range row {
						cell := ui.Column(c.Key(j)).Width(width).Shrink(0).Padding(0, 6).Gap(4)
						cell.Children(func() {
							t := ui.Text(c, value).FontSize(13).Selectable().MinWidth(0)
							if i == 0 {
								t.FontWeight(600).TextColor(k.Text2)
							}
							if len(d.series) > 0 && i > 0 && j == 1 {
								if maxV > 0 {
									ui.Box(c).Height(4).Radius(2).Width(float32(d.series[i-1]/maxV) * (width - 12)).Background(k.Accent)
								}
							}
						})
					}
				})
			}
		})
	})
}

func developerTree(c *ui.Context, d *developerResult, actions tasksActions) {
	skip := 100
	for i, n := range d.tree {
		if n.depth > skip {
			continue
		}
		skip = 100
		b := ui.ButtonBase(c.Key(i)).Justify(ui.Start).Label(n.name).Padding(3, 0, 3, float32(n.depth)*12)
		collapsed := ui.Local(b, "tree", func() bool { return false })
		prefix := "    "
		if n.branch {
			if b.Clicked() {
				*collapsed = !*collapsed
			}
			prefix = "⌄  "
			if *collapsed {
				prefix = "›  "
				skip = n.depth
			}
		} else if b.Clicked() && d.task != "" {
			actions.openDeveloperPath(d, n.path)
		}
		b.Children(func() { ui.Text(c, prefix+n.name).Font("monospace").FontSize(12.5).MinWidth(0) })
	}
}

func developerTodos(c *ui.Context, d *developerResult, actions tasksActions) {
	var remaining []string
	for i, t := range d.todos {
		row := ui.Row(c.Key(i)).MinWidth(0)
		done := ui.Local(row, t.name, func() bool { return t.done })
		row.Children(func() { ui.Checkbox(c, done, t.name).MinWidth(0) })
		if !*done {
			remaining = append(remaining, t.name)
		}
	}
	if len(remaining) > 0 && d.task != "" {
		if linkButton(c.Key("next"), i18n.T("Continue remaining items (%d)", len(remaining))).Clicked() {
			actions.prepareDeveloperFollowUp(d.task, strings.Join(remaining, "\n"))
		}
	}
}

// Every point is centered over its own date. Narrow panels scroll the plot
// and labels together, with no change in the scale or ordering.
func developerTrend(c *ui.Context, d *developerResult, k *tokens, peak float64) {
	scroll := ui.ScrollHorizontal(c.Key("timeline")).MinWidth(0).Padding(0, 0, 6, 0)
	n := float32(len(d.series))
	cell := max(float32(64), scroll.Bounds().W/n)
	for _, row := range d.table[1:] {
		for _, v := range row {
			cell = max(cell, min(210, float32(len([]rune(v)))*12+10))
		}
	}
	if scroll.Bounds().W > 0 && cell*n > scroll.Bounds().W+1 {
		ui.Text(c, i18n.T("Scroll sideways for more dates")).FontSize(11).TextColor(k.Text2)
	}
	scroll.Children(func() {
		ui.Column(c).Width(cell * n).Shrink(0).Children(func() {
			plot := ui.Box(c.Key("line")).Height(115).Width(cell * n)
			plot.Draw(func(p *ui.Painter, r ui.Rect) {
				for _, h := range []float32{28, 68, 108} {
					p.Line(r.X+cell/2, r.Y+h, r.X+r.W-cell/2, r.Y+h, 1, k.Line)
				}
				path := new(ui.Path)
				for i, v := range d.series {
					x, y := r.X+cell*(float32(i)+.5), r.Y+108-80*float32(v/peak)
					if i == 0 {
						path.MoveTo(x, y)
					} else {
						path.LineTo(x, y)
					}
				}
				p.StrokePath(path, 2, k.AccentInk)
				for i, v := range d.series {
					x, y := r.X+cell*(float32(i)+.5), r.Y+108-80*float32(v/peak)
					p.FillPath(new(ui.Path).Circle(x, y, 5), k.Subtle)
					p.FillPath(new(ui.Path).Circle(x, y, 3.5), k.AccentInk)
				}
			})
			plot.Children(func() {
				for i, v := range d.series {
					ui.Text(c.Key(i), d.table[i+1][1]).Absolute().Left(cell * float32(i)).Top(82 - 80*float32(v/peak)).Width(cell).TextAlign(ui.Center).FontSize(13).FontWeight(600).SingleLine().Ellipsis("…").Tooltip(d.table[i+1][1])
				}
			})
			ui.Row(c).Padding(5, 0).Children(func() {
				for i, row := range d.table[1:] {
					ui.Text(c.Key(i), row[0]).Width(cell).TextAlign(ui.Center).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").Tooltip(row[0])
				}
			})
		})
	})
}
