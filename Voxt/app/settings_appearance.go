package main

// Settings → Appearance: the theme and its accent, the recording bar
// (settings_overlay.go), and the text and the sidebar.

import (
	"fmt"
	"runtime"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsAppearanceLocalUI struct {
	theme           int
	scale           int
	font            int
	reduceMotion    bool
	sidebar         []sidebarSetting
	sidebarOpen     bool
	featureControls bool

	colorPalette     ui.Color // the picker's colour
	colorPaletteOf   string   // the saved palette colorPalette was last set from
	colorEditorOpen  bool
	colorPanelNative bool   // the system panel, rather than the fallback picker, is in use
	colorPanelColor  string // the colour last sent to the system panel
}

// showSystemColorPanel opens the system panel and reports whether this
// platform has one. Tests replace it; other platforms keep the picker.
var showSystemColorPanel = func(color ui.Color, changed func(ui.Color)) bool {
	if runtime.GOOS != "darwin" {
		return false
	}
	return mygo.App.ShowColorPanel(mygo.ColorPanelOptions{
		Color: mygo.Color{R: color.R, G: color.G, B: color.B, A: 255},
		Changed: func(next mygo.Color) {
			changed(ui.RGB(next.R, next.G, next.B))
		},
	})
}

func appearanceSettings(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI) {
	settingGroup(c, "", func() {
		settingRow(c, "theme", i18n.T("Theme"), "", func() {
			if segmented(c.Key("theme-seg"), &local.theme, state.ThemeOptions...).Label(i18n.T("Theme")).Changed() {
				actions.setTheme(state.ThemeValues[local.theme])
			}
		})
		paletteSettings(c, state, actions, local)
		settingRow(c, "motion", i18n.T("Reduce motion"), i18n.T("Also follows the system setting"), func() {
			if toggle(c.Key("motion-switch"), &local.reduceMotion).Label(i18n.T("Reduce motion")).Changed() {
				actions.setReduceMotion(local.reduceMotion)
			}
		})
	})
}

func textAndWindowSettings(c *ui.Context, state settingsAppearanceViewState, font string, actions settingsAppearanceActions, local *settingsAppearanceLocalUI) {
	if settingsSearchQuery == "" {
		ui.Column(c).Shrink(0).Children(func() {
			groupTitle(c, i18n.T("Text and window"), nil)
			windowPreview(c, font)
		})
	}
	settingGroup(c, "", func() {
		fontRow(c, state, actions, local)
		settingRow(c, "scale", i18n.T("Interface size"), "", func() {
			if segmented(c.Key("scale-seg"), &local.scale, state.ScaleOptions...).Label(i18n.T("Interface size")).Changed() {
				actions.setInterfaceScale(state.ScaleValues[local.scale])
			}
		})
	})
}

func sidebarSettings(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI) {
	settingGroup(c, "", func() {
		settingRow(c, "sidebar-features", i18n.T("Features in the sidebar"), "", func() {
			label := i18n.T("Show all features")
			for _, item := range local.sidebar {
				if !item.Visible {
					label = i18n.T("Show selected features")
					break
				}
			}
			button := dropButton(c.Key("sidebar-picker"), icons.SidebarMinimalistic, label)
			if button.Clicked() {
				local.sidebarOpen = !local.sidebarOpen
				local.featureControls = false
			}
			ui.Popover(c, button, &local.sidebarOpen, func() {
				t := c.Theme()
				ui.Column(c).MinWidth(px(t, 140)).Gap(px(t, sp2)).Padding(px(t, sp1)).Children(func() {
					if local.featureControls {
						if quietButton(c.Key("back-to-links"), icons.AltArrowLeft, i18n.T("Features in the sidebar")).Clicked() {
							local.featureControls = false
						}
						featureSwitches(c, state.Features, actions)
						return
					}
					for i := range local.sidebar {
						item := &local.sidebar[i]
						if checkbox(c.Key("feature-"+item.Path[1:]), &item.Visible, item.Title).Label(i18n.T("Show %s in sidebar", item.Title)).Changed() {
							actions.setSidebarVisible(item.Path, item.Visible)
						}
					}
					if quietButton(c.Key("feature-controls"), icons.Settings, i18n.T("Enable or disable features")).Clicked() {
						local.featureControls = true
					}
				})
			})
		})
	})
}

// These switches control the features themselves, independently of pinning links.
func featureSwitches(c *ui.Context, features []settingsAppearanceFeatureViewState, actions settingsAppearanceActions) {
	t := c.Theme()
	for _, feature := range features {
		// Voice tools can be unpinned, but have no feature-wide off switch.
		switch feature.ID {
		case "transcribe", "translate", "rewrite":
			continue
		}
		on := feature.On
		ui.Row(c.Key("power-" + feature.ID)).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, feature.Title).Grow(1)
			if toggle(c.Key("power-switch-"+feature.ID), &on).Label(i18n.T("Features in the sidebar") + ": " + feature.Title).Changed() {
				switch feature.ID {
				case "notes":
					actions.setNotesOn(on)
				case "meetings":
					actions.setMeetingsOn(on)
				case "tasks":
					actions.setTasksFeatureOn(on)
				case "sglive":
					actions.setSGLiveOn(on)
				default:
					actions.setFeatureOn(feature.ID, on)
				}
			}
		})
	}
}

// fontRow chooses the reading font preset for content surfaces.
func fontRow(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI) {
	title := i18n.T("Reading font")
	settingRow(c, "font", title, i18n.T("Main window, live text, cards, History, Notes and captions"), func() {
		if segmented(c.Key("font-seg"), &local.font, state.FontOptions...).Label(title).Changed() {
			if local.font >= 0 && local.font < len(state.FontValues) {
				actions.setFont(state.FontValues[local.font])
			}
		}
	})
}

// paletteSettings is the Color row: Default or Custom opens the system
// color panel on macOS, or the fallback picker elsewhere, with previews of
// the palette in light and dark.
func paletteSettings(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI) {
	title := i18n.T("Accent colour")
	if !settingsSearchShows(title, "Color palette") {
		return
	}
	choose := func(color ui.Color) {
		color.A = 255
		local.colorPalette = color
		local.colorPaletteOf = fmt.Sprintf("#%02x%02x%02x", color.R, color.G, color.B)
		actions.setPaletteColor(local.colorPaletteOf)
		c.Invalidate()
	}
	openPanel := func() {
		local.colorPanelNative = showSystemColorPanel(local.colorPalette, choose)
		if local.colorPanelNative {
			local.colorPanelColor = local.colorPaletteOf
		}
	}
	if local.colorPaletteOf != state.Palette {
		// Reset color, a failed save or another window changed it.
		local.colorPalette, local.colorPaletteOf = ui.Hex(state.Palette), state.Palette
	}
	if local.colorPanelNative && local.colorEditorOpen && local.colorPanelColor != local.colorPaletteOf {
		openPanel()
	}
	t := c.Theme()
	k := tok(t)
	inGroup(c, ui.Column(c.Key("palette-setting")).Shrink(0).Justify(ui.Center)).Children(func() {
		parts := ui.CollapsibleBase(c, &local.colorEditorOpen)
		trigger := parts.Trigger.MinHeight(px(t, 24)).Gap(px(t, 4)).AlignItems(ui.Center).Radius(px(t, radiusControl)).Label(title)
		trigger.Children(func() {
			ui.Text(c, title).SingleLine().Shrink(0)
			ui.Spacer(c)
			value := i18n.T("Custom")
			if state.Palette == "" || state.Palette == state.DefaultPalette {
				value = i18n.T("Default")
			}
			if state.Palette != "" {
				ui.Box(c).Size(px(t, 12), px(t, 12)).Radius(px(t, 6)).Background(ui.Hex(state.Palette)).Shrink(0)
			}
			ui.Text(c, value).TextColor(k.Text2).SingleLine().Shrink(0)
			ui.DisclosureArrow(c, 90*parts.Progress())
		})
		if parts.Trigger.Changed() {
			if local.colorEditorOpen {
				openPanel()
			} else {
				local.colorPanelNative, local.colorPanelColor = false, ""
			}
		}
		panel := parts.Panel(func() {
			ui.Row(c).Wrap().Gap(px(t, sp4)).AlignItems(ui.Start).Children(func() {
				reset := func() {
					if quietButton(c.Key("palette-reset"), icons.Refresh, i18n.T("Reset color")).Disabled(state.Palette == state.DefaultPalette).Clicked() {
						actions.setPaletteColor(state.DefaultPalette)
					}
				}
				if local.colorPanelNative {
					reset()
				} else {
					picker := ui.OpaqueColorPicker(c.Key("theme-color"), &local.colorPalette, reset).Width(px(t, 246)).Label(title)
					if picker.Changed() {
						choose(local.colorPalette)
					}
				}
				ui.Column(c).Basis(px(t, 158)).Grow(1).Gap(px(t, sp2)).Label(i18n.T("Preview")).Children(func() {
					palettePreview(c, state.Palette, false, i18n.T("Light"))
					palettePreview(c, state.Palette, true, i18n.T("Dark"))
				})
			})
		})
		if panel.Valid() {
			panel.Padding(px(t, sp2), 0, 0)
		}
	})
}

func palettePreview(c *ui.Context, color string, dark bool, label string) {
	t := c.Theme()
	k := paletteTokens(color, dark)
	ui.Column(c).Height(px(t, 92)).Radius(px(t, radiusCard)).Border(hairline, k.PopLine).Background(k.Bg).Clip().Children(func() {
		ui.Row(c).Height(px(t, 25)).Shrink(0).Padding(0, px(t, sp3)).AlignItems(ui.Center).Gap(px(t, sp2)).Children(func() {
			ui.Box(c).Size(px(t, 7), px(t, 7)).Radius(px(t, 3.5)).Background(k.Accent).Shrink(0)
			ui.Text(c, label).FontSize(px(t, fsMicro)).FontWeight(600).TextColor(k.Text2)
		})
		ui.Box(c).Height(1).Shrink(0).BorderWidth(hairline, 0, 0, 0).BorderColor(k.Line)
		ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
			ui.Column(c).Width(px(t, 44)).Shrink(0).Padding(px(t, 6)).Gap(px(t, 5)).Background(k.Sidebar).Children(func() {
				ui.Box(c).Height(px(t, 15)).Radius(px(t, 4)).Background(k.Pressed).Center().Children(func() {
					ui.Icon(c, icons.VoxtTranscribe.Bold).Size(px(t, 9), px(t, 9)).TextColor(k.AccentInk)
				})
				ui.Box(c).Height(px(t, 3)).Width(px(t, 18)).Radius(px(t, 1.5)).Background(k.Ink(.16)).Margin(0, 0, 0, px(t, 4))
			})
			ui.Box(c).Width(1).Shrink(0).BorderWidth(0, 0, 0, hairline).BorderColor(k.Line)
			ui.Column(c).Grow(1).MinWidth(0).Padding(px(t, sp2)).Justify(ui.Center).Children(func() {
				ui.Row(c).Height(px(t, 30)).Gap(px(t, sp2)).Padding(0, px(t, sp2)).AlignItems(ui.Center).
					Radius(px(t, radiusControl)).Background(k.Subtle).Children(func() {
					ui.Icon(c, icons.VoxtTranscribe.Bold).Size(px(t, 12), px(t, 12)).TextColor(k.AccentInk).Shrink(0)
					ui.Text(c, i18n.T("Transcribe")).FontSize(px(t, fsMicro)).FontWeight(600).TextColor(k.Text).SingleLine().Ellipsis("…").MinWidth(0)
				})
			})
		})
	})
}
