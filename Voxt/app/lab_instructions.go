package main

// The instructions of a feature's Polish step, a row for each layer, and
// their test on the user's own text.

import (
	"strconv"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// labInstructions are what the AI service is told, in the order it is sent.
// flash is the row to light up for a moment, 0 to 1.
func labInstructions(c *ui.Context, state *labTestViewState, form *llmDebugUI, local *labLocalUI, trailing func(), open func(id string)) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("lab-layers")).Gap(px(t, sp2)).Shrink(0).Children(func() {
		ui.Column(c).Shrink(0).Children(func() {
			groupTitle(c, i18n.T("Instructions"), func() {
				if trailing != nil {
					trailing()
				}
				label := i18n.T("Show the full text")
				if local.full {
					label = i18n.T("Hide the full text")
				}
				if ghostButton(c.Key("lab-full"), label).FontWeight(400).Expanded(local.full).Clicked() {
					local.full = !local.full
				}
			})
			groupCard(c.Key("lab-layer-card")).Children(func() {
				for i := range state.Layers {
					layer := &state.Layers[i]
					if local.flash == layer.ID {
						defer func() { local.flash = "" }()
						c.AnimationFrame() // it fades from the next frame on
					}
					labLayer(c, i+1, layer, local.flash == layer.ID, func() { open(layer.ID) }, func() {
						if form.skipped == nil {
							form.skipped = map[string]bool{}
						}
						form.skipped[layer.ID] = !layer.Skipped
					})
				}
			})
		})
		note := i18n.T("Sent to the AI in this order, every time. Open one to read or change it.")
		if state.OnlyInApps {
			note = i18n.T("AI polish is off. These are sent, in this order, only in the apps whose rule turns it on.")
		}
		groupNote(c, note)
		if !local.full {
			return
		}
		full := groupCard(c.Key("lab-full-text")).Padding(px(t, sp3), px(t, 14)).Gap(px(t, sp3)).Margin(px(t, 2), 0, 0, 0).
			Transition(ui.ElementTransition{Duration: 150 * time.Millisecond, Enter: &ui.Motion{}})
		full.Children(func() {
			for i := range state.Layers {
				layer := &state.Layers[i]
				if layer.Unsent {
					continue
				}
				block := ui.Column(c.Key(layer.ID)).Gap(px(t, 3))
				if layer.Skipped {
					block.Opacity(.4)
				}
				block.Children(func() {
					ui.Text(c, strconv.Itoa(i+1)+"  "+layer.Title).FontSize(px(t, fsMono)).FontWeight(600).TextColor(k.Ink(.55))
					ui.Text(c, layer.Text).Font("monospace").FontSize(px(t, fsMono)).LineHeight(1.55).TextColor(k.Ink(.78)).Selectable()
				})
			}
		})
	})
}

func labLayer(c *ui.Context, n int, layer *labLayerViewState, flash bool, open, skip func()) {
	t := c.Theme()
	k := tok(t)
	row := ui.Row(c.Key("layer-" + layer.ID)).AlignItems(ui.Center).Shrink(0)
	if n > 1 {
		row.BorderWidth(hairline, 0, 0, 0).BorderColor(k.Ink(.08))
	}
	hovered := row.Hovered()
	row.Transition(ui.ElementTransition{Duration: 800 * time.Millisecond, Colors: true})
	switch {
	case flash:
		row.Background(labColor(t).Alpha(.18))
	case hovered:
		row.Background(k.Ink(.035)).Transition(ui.ElementTransition{})
	}
	if layer.Skipped {
		row.Opacity(.4)
	}
	row.Children(func() {
		var name ui.Element
		if layer.Fixed {
			name = ui.Row(c.Key("name")).Role(ui.RoleGroup)
		} else {
			name = ui.ButtonBase(c.Key("name")).Justify(ui.Start)
		}
		// The eye lies over the button, not in it: a control in a button
		// is none to VoiceOver.
		const eyeSize, chevron = 24, 13
		name.Label(layer.Title).Grow(1).MinWidth(0).MinHeight(px(t, 38)).Padding(0, px(t, 10), 0, px(t, 12)).Gap(px(t, 10)).AlignItems(ui.Center)
		name.Children(func() {
			ui.Text(c, strconv.Itoa(n)).FontSize(px(t, fsMicro)).TextColor(k.Text3).Width(px(t, 14)).Shrink(0)
			ui.Text(c, layer.Title).FontWeight(500).SingleLine().Shrink(0)
			if layer.Locked {
				ui.Icon(c, icons.LineLock.Linear).Size(px(t, 13), px(t, 13)).TextColor(k.Ink(.34)).Shrink(0)
			}
			ui.Spacer(c)
			truncText(c, layer.Value).FontSize(px(t, fsCaption)).TextColor(k.Ink(.55))
			ui.Box(c).Width(px(t, eyeSize)).Shrink(0)
			next := ui.Box(c).Size(px(t, chevron), px(t, chevron)).Shrink(0)
			if !layer.Fixed {
				next.Children(func() {
					ui.Icon(c, icons.LineForward.Linear).Size(px(t, chevron), px(t, chevron)).TextColor(k.Ink(.45))
				})
			}
		})
		icon, tip := icons.LineEye, i18n.T("Leave out when testing")
		if layer.Skipped {
			icon, tip = icons.LineEyeOff, i18n.T("Include when testing")
		}
		eye := iconButtonSized(c.Key("eye"), icon, tip, eyeSize, 13).Label(i18n.T("Include %s when testing", layer.Title)).Checked(!layer.Skipped).
			Absolute().Right(px(t, 10+chevron+10)).Top(px(t, (38-eyeSize)/2))
		// It waits for the pointer or the keyboard, unless it is off.
		shown := float32(0)
		if hovered || eye.FocusVisible() || layer.Skipped {
			shown = 1
		}
		eye.Opacity(eye.Animate("shown", shown, hoverFade))
		if eye.Clicked() {
			skip()
		}
		if !layer.Fixed && name.Clicked() {
			open()
		}
	})
}

// labTest tries the instructions on the user's own text, in place.
func labTest(c *ui.Context, state *labTestViewState, form *llmDebugUI, setUp, run func()) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("lab-test")).Gap(px(t, sp2)).Shrink(0).Children(func() {
		ui.Column(c).Shrink(0).Children(func() {
			groupTitle(c, i18n.T("Test"), nil)
			groupCard(c.Key("lab-test-card")).Padding(px(t, sp3), px(t, 14)).Gap(px(t, 10)).Children(func() {
				if len(state.Models) == 0 {
					ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
						ui.Text(c, i18n.T("Testing needs an AI service")).TextColor(k.Text2).Grow(1).MinWidth(0)
						if ui.Button(c.Key("lab-test-setup"), i18n.T("Set up…")).Clicked() {
							setUp()
						}
					})
					return
				}
				ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
					if len(state.Apps) > 1 {
						popupMenu(c.Key("lab-test-rule"), i18n.T("In %s", form.preset), i18n.T("Test as if you’re in"), state.Apps, &form.preset)
					}
					input := ui.TextInput(c.Key("lab-test-input"), &form.input).Label(state.InputLabel).Placeholder(state.InputLabel).
						Font("monospace").FontSize(px(t, fsMono)).Height(px(t, 24)).PaddingY(0).Grow(1).Basis(0).MinWidth(px(t, 120))
					popupMenu(c.Key("lab-test-model"), form.model, i18n.T("AI service"), state.Models, &form.model)
					if (primaryButton(c.Key("lab-test-run"), i18n.T("Run")).Disabled(!state.CanRun).Clicked() || input.Submitted()) && state.CanRun {
						run()
					}
				})
				ui.Column(c.Key("lab-test-result")).MinHeight(px(t, 22)).Gap(px(t, 4)).Justify(ui.Center).Shrink(0).Children(func() {
					switch {
					case state.Running:
						glowWords(c, "lab-test-glow", i18n.T("Running the instructions"), px(t, fsBody), 400, time.Time{}, !c.Preferences().ReduceMotion)
					case state.Error != "":
						warnLine(c, state.Error)
					case state.Answer != "":
						ui.Text(c, state.Answer).LineHeight(1.55).TextColor(k.Ink(1)).Selectable()
						caption(c, state.Meta)
					default:
						ui.Text(c, i18n.T("Run to see what this stack returns")).LineHeight(1.55).TextColor(k.Text3)
					}
				})
			})
		})
		groupNote(c, i18n.T("Nothing is typed anywhere."))
	})
}

// popupMenu is a drop-down whose button shows label and whose menu checks
// the option in *chosen.
func popupMenu(c *ui.Context, label, name string, options []string, chosen *string) ui.Element {
	return menuFace(c, ui.Button(c, "").Label(name), label).Menu(func(menu *ui.Menu) {
		for _, option := range options {
			if menu.Item(option).Checked(option == *chosen).Chosen() {
				*chosen = option
			}
		}
	})
}

// menuFace gives a button the look of a drop-down showing label.
func menuFace(c *ui.Context, b ui.Element, label string) ui.Element {
	t := c.Theme()
	k := tok(t)
	b.Height(px(t, 24)).Padding(0, px(t, 5), 0, px(t, 10)).Gap(px(t, sp2)).MaxWidth(px(t, 280)).Shrink(1).MinWidth(px(t, 90)).Justify(ui.SpaceBetween)
	return b.Children(func() {
		ui.Text(c, label).SingleLine().Ellipsis("…").MinWidth(0)
		ui.Box(c).Size(px(t, 14), px(t, 16)).Radius(px(t, 4)).Background(k.Accent).Shrink(0).Draw(func(p *ui.Painter, r ui.Rect) {
			var path ui.Path
			x, w := r.X+r.W/2, r.W*.2
			path.MoveTo(x-w, r.Y+r.H*.41).LineTo(x, r.Y+r.H*.25).LineTo(x+w, r.Y+r.H*.41)
			path.MoveTo(x-w, r.Y+r.H*.59).LineTo(x, r.Y+r.H*.75).LineTo(x+w, r.Y+r.H*.59)
			p.StrokePath(&path, px(t, 1.25), k.OnAccent)
		})
	})
}
