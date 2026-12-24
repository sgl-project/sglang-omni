package main

import (
	"math"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// panelCapsule is the folded panel: a ring of the plan, or a dot of the
// tone, and the line.
func panelCapsule(c *ui.Context, capsule *taskPanelCapsule, k *tokens, look taskPanelLook, dismiss func()) ui.Element {
	color := toneColor(k, capsule.Tone)
	face := overlaySurface(ui.ButtonBase(c.Key("panel-capsule")).Shrink(0), k, panelCapsuleH/2, look.Alpha).Height(panelCapsuleH).Label(capsule.Text)
	// The overlay's notice, as it looks (overlay_face.go): its padding,
	// icon slot and text; it stays and changes as the tasks go.
	face.Padding(0, layout.PillPadX-layout.Border).MaxWidth(panelCapsuleW)
	if capsule.Tone == toneNeed {
		face.Border(1, k.Accent.Alpha(0.7))
	}
	face.Children(func() {
		ui.Row(c).Gap(layout.Gap).AlignItems(ui.Center).Height(panelCapsuleH).Children(func() {
			ui.Box(c).Size(layout.IconSlot, panelCapsuleH).Shrink(0).Center().Children(func() {
				if capsule.Tone == toneWork {
					panelRing(c, capsule.Fraction, color, look.Motion)
				} else {
					toneMark(c, k, capsule.Tone, layout.IconSize)
				}
			})
			ui.Text(c, capsule.Text).FontSize(layout.NoticeSize).TextColor(k.Text).SingleLine().Ellipsis("…").MinWidth(0)
			if capsule.Sends {
				ui.Icon(c, icons.UploadMinimalistic.Linear).Size(14, 14).TextColor(k.Accent).Label(i18n.T("Sending the screen")).Shrink(0)
			}
			switch {
			case capsule.Hint != "" && capsule.Tone == toneNeed:
				// The one capsule the user must see at once: its key in the accent.
				ui.Text(c, capsule.Hint).FontSize(11).FontWeight(600).TextColor(ui.RGB(255, 255, 255)).Padding(1, 6).Radius(5).Background(k.Accent).SingleLine().Shrink(0)
			case capsule.Hint != "":
				ui.Text(c, capsule.Hint).FontSize(11).TextColor(k.Text2).Padding(1, 6).Radius(5).Background(ovInk(c, 0.1)).SingleLine().Shrink(0)
			}
			dismiss()
		})
	})
	return face
}

// panelRing is a task's ring: the part of its plan done, and a turning
// arc while there is no plan.
func panelRing(c *ui.Context, fraction float32, color ui.Color, motion bool) {
	ui.Box(c.Key("ring")).Size(14, 14).Shrink(0).Draw(func(p *ui.Painter, r ui.Rect) {
		cx, cy, radius := r.X+r.W/2, r.Y+r.H/2, r.W/2-1.5
		p.StrokePath(new(ui.Path).Circle(cx, cy, radius), 2, color.Alpha(0.25))
		from, to := float32(0), fraction
		if fraction <= 0 {
			turn := float32(0)
			if motion {
				turn = float32(math.Mod(float64(p.Now().UnixMilli())/1200, 1))
				p.AnimationFrame()
			}
			from, to = turn, turn+0.28
		}
		if to > 1 {
			p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(from, 1), 2, color)
			p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(0, to-1), 2, color)
			return
		}
		p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(from, to), 2, color)
	})
}
