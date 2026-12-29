package main

// Settings → Appearance: the theme and its accent, the recording bar
// (settings_overlay.go), and the text and the sidebar.

import (
	"fmt"
	"runtime"
	"strings"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/plugins/glass"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type settingsAppearanceLocalUI struct {
	theme           int
	scale           int
	font            int
	reduceMotion    bool
	sidebar         []sidebarSetting
	sidebarOpen     bool
	featureControls bool

	colorEditorOpen, cardEditorOpen bool

	colorPalette      ui.Color // the picker's accent colour
	colorPaletteOf    string   // the saved accent colorPalette was last set from
	colorBackground   ui.Color // the picker's background colour
	colorBackgroundOf string   // the saved background colorBackground was last set from
	colorTarget       int      // 0: accent, 1: background
	colorPanelNative  bool     // the system panel, rather than the fallback picker, is in use
	colorPanelColor   string   // the colour last sent to the system panel
}

const paletteTargetBackground = 1

// showSystemColorPanel opens the system panel and reports whether this
// platform has one. Tests replace it; other platforms keep the picker.
var showSystemColorPanel = func(color ui.Color, changed func(ui.Color)) bool {
	if runtime.GOOS != "darwin" || !mygo.App.IsReady() {
		return false
	}
	return mygo.App.ShowColorPanel(mygo.ColorPanelOptions{
		Color: mygo.Color{R: color.R, G: color.G, B: color.B, A: 255},
		Changed: func(next mygo.Color) {
			changed(ui.RGB(next.R, next.G, next.B))
		},
	})
}

func appearanceSettings(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI, opacity float64) {
	settingGroup(c, "", func() {
		settingRow(c, "theme", i18n.T("Theme"), "", func() {
			if segmented(c.Key("theme-seg"), &local.theme, state.ThemeOptions...).Label(i18n.T("Theme")).Changed() {
				actions.setTheme(state.ThemeValues[local.theme])
			}
		})
		alpha := layout.FaceAlpha(opacity)
		appearancePaletteSettings(c, state, local, actions, alpha, &local.colorEditorOpen, &local.cardEditorOpen, i18n.T("Accent colour"),
			i18n.T("Buttons, switches and links"), state.Palette, state.DefaultPalette, actions.setPaletteColor)
		appearancePaletteSettings(c, state, local, actions, alpha, &local.cardEditorOpen, &local.colorEditorOpen, i18n.T("Card tint"),
			i18n.T("Tints floating cards only"), state.CardTint, "", actions.setCardTint)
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
		settingRow(c, "scale", i18n.T("Interface size"), i18n.T("Font size for the main window and cards"), func() {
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

// appearancePaletteSettings keeps the card-tint picker small and gives the
// accent picker its presets, background editor and system colour panel.
func appearancePaletteSettings(c *ui.Context, state settingsAppearanceViewState, local *settingsAppearanceLocalUI, actions settingsAppearanceActions, alpha float32, open, other *bool, title, hint, current, original string, choose func(string)) {
	if original != "" {
		paletteAccentSettings(c, state, local, actions, alpha, open, other, title, hint, current, original)
		return
	}
	paletteSettings(c, state, alpha, open, other, title, hint, current, original, choose)
}

// The two pickers share the same preview and open one at a time.
func paletteSettings(c *ui.Context, state settingsAppearanceViewState, alpha float32, open, other *bool, title, hint, current, original string, choose func(string)) {
	if !settingsSearchShowsWith([]string{hint}, title) {
		return
	}
	t := c.Theme()
	k := tok(t)
	inGroup(c, ui.Column(c.Key(title)).Shrink(0).Justify(ui.Center)).Children(func() {
		parts := ui.CollapsibleBase(c, open)
		trigger := parts.Trigger.MinHeight(px(t, 24)).Gap(px(t, 4)).AlignItems(ui.Center).Radius(px(t, radiusControl)).Label(title)
		cardTint := original == ""
		if cardTint {
			trigger.Tooltip(hint)
		}
		trigger.Children(func() {
			ui.Text(c, title).SingleLine().Shrink(0)
			if cardTint && (trigger.Hovered() || trigger.FocusWithin()) {
				ui.Icon(c, icons.InfoCircle.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text2).PassThrough()
			}
			ui.Spacer(c)
			value := i18n.T("Custom")
			if current == "" {
				value = i18n.T("No tint")
			} else if current == original {
				value = i18n.T("Default")
			}
			if current != "" {
				fill := ui.Hex(current)
				if current == defaultPalette {
					fill = k.Accent
				}
				ui.Box(c).Size(px(t, 12), px(t, 12)).Radius(px(t, 6)).Background(fill).Border(hairline, k.PopLine).Shrink(0)
			}
			ui.Text(c, value).TextColor(k.Text2).SingleLine().Shrink(0)
			ui.DisclosureArrow(c, 90*parts.Progress())
		})
		if trigger.Changed() && *open {
			*other = false
		}
		panel := parts.Panel(func() {
			ui.Column(c).Gap(px(t, sp3)).Children(func() {
				ui.Row(c).Wrap().Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
					colourStrip(c, current, choose)
					ui.Column(c).Basis(px(t, 158)).Grow(1).Gap(px(t, sp1)).AlignItems(ui.End).Children(func() {
						if quietButton(c.Key("reset"), icons.Refresh, i18n.T("Reset color")).Disabled(current == original).Clicked() {
							choose(original)
						}
						if !cardTint {
							caption(c, hint)
						}
					})
				})
				ui.Row(c).Wrap().Gap(px(t, sp2)).Label(i18n.T("Preview")).Children(func() {
					palettePreview(c, sessionCardTheme(state.Palette, state.CardTint, false, false, false), alpha, i18n.T("Light"))
					palettePreview(c, sessionCardTheme(state.Palette, state.CardTint, true, false, false), alpha, i18n.T("Dark"))
					palettePreview(c, sessionCardTheme(state.Palette, state.CardTint, true, true, false), alpha, i18n.T("Pure black"))
				})
			})
		})
		if panel.Valid() {
			panel.Padding(px(t, sp2), 0, 0)
		}
	})
}

func paletteAccentSettings(c *ui.Context, state settingsAppearanceViewState, local *settingsAppearanceLocalUI, actions settingsAppearanceActions, alpha float32, open, other *bool, title, hint, current, original string) {
	if !settingsSearchShows(title, hint, "Color palette", "Background colour", "Palette presets") {
		return
	}
	chooseAccent := func(color ui.Color) {
		color.A = 255
		local.colorPalette = color
		local.colorPaletteOf = fmt.Sprintf("#%02x%02x%02x", color.R, color.G, color.B)
		actions.setPaletteColors(local.colorPaletteOf, state.Background)
		c.Invalidate()
	}
	chooseBackground := func(color ui.Color) {
		color.A = 255
		local.colorBackground = color
		local.colorBackgroundOf = fmt.Sprintf("#%02x%02x%02x", color.R, color.G, color.B)
		actions.setPaletteColors(state.Palette, local.colorBackgroundOf)
		c.Invalidate()
	}
	choose := func(color ui.Color) {
		if local.colorTarget == paletteTargetBackground {
			chooseBackground(color)
			return
		}
		chooseAccent(color)
	}
	openPanel := func() {
		color := local.colorPalette
		if local.colorTarget == paletteTargetBackground {
			color = local.colorBackground
		}
		local.colorPanelNative = showSystemColorPanel(color, choose)
		if local.colorPanelNative {
			local.colorPanelColor = local.colorPaletteOf
			if local.colorTarget == paletteTargetBackground {
				local.colorPanelColor = local.colorBackgroundOf
			}
		}
	}
	if local.colorPaletteOf != state.Palette {
		// Reset color, a failed save or another window changed it.
		local.colorPalette, local.colorPaletteOf = ui.Hex(state.Palette), state.Palette
	}
	if local.colorBackgroundOf != state.Background {
		local.colorBackgroundOf = state.Background
		local.colorBackground = ui.Hex("#ffffff")
		if state.Background != "" {
			local.colorBackground = ui.Hex(state.Background)
		}
	}
	currentPanelColor := local.colorPaletteOf
	if local.colorTarget == paletteTargetBackground {
		currentPanelColor = local.colorBackgroundOf
	}
	if local.colorPanelNative && *open && local.colorPanelColor != currentPanelColor {
		openPanel()
	}
	t := c.Theme()
	k := tok(t)
	inGroup(c, ui.Column(c.Key(title)).Shrink(0).Justify(ui.Center)).Children(func() {
		parts := ui.CollapsibleBase(c, open)
		trigger := parts.Trigger.MinHeight(px(t, 24)).Gap(px(t, 4)).AlignItems(ui.Center).Radius(px(t, radiusControl)).Label(title)
		trigger.Children(func() {
			ui.Text(c, title).SingleLine().Shrink(0)
			ui.Spacer(c)
			value := i18n.T("Custom")
			if state.Palette == "" || state.Palette == state.DefaultPalette {
				value = i18n.T("Default")
			}
			for _, preset := range state.Presets {
				if preset.ID == "default" {
					continue
				}
				if preset.Accent == state.Palette && preset.Background == state.Background {
					value = preset.Name
					break
				}
			}
			if state.Background != "" {
				ui.Box(c).Size(px(t, 12), px(t, 12)).Radius(px(t, 6)).Background(ui.Hex(state.Background)).Shrink(0)
			}
			if state.Palette != "" {
				ui.Box(c).Size(px(t, 12), px(t, 12)).Radius(px(t, 6)).Background(ui.Hex(state.Palette)).Shrink(0)
			}
			ui.Text(c, value).TextColor(k.Text2).SingleLine().Shrink(0)
			ui.DisclosureArrow(c, 90*parts.Progress())
		})
		if trigger.Changed() {
			if *open {
				*other = false
				openPanel()
			} else {
				local.colorPanelNative, local.colorPanelColor = false, ""
			}
		}
		panel := parts.Panel(func() {
			ui.Row(c).Wrap().Gap(px(t, sp4)).AlignItems(ui.Start).Children(func() {
				ui.Column(c).Basis(px(t, 246)).Grow(1).Gap(px(t, sp2)).Children(func() {
					if !local.colorPanelNative {
						colourStrip(c, state.Palette, func(hex string) { choose(ui.Hex(hex)) })
					}
					ui.Row(c).Wrap().Gap(px(t, sp2)).Children(func() {
						for _, preset := range state.Presets {
							preset := preset
							button := ui.ButtonBase(c.Key("palette-preset-"+preset.ID)).Height(px(t, 30)).Padding(px(t, 4), px(t, 6)).Gap(px(t, 6)).Radius(px(t, radiusControl)).Background(k.Fill).Border(hairline, k.Line).Label(preset.Name)
							button.Children(func() {
								background := preset.Background
								if background == "" {
									defaultBackground := paletteTokensMode("", t.Dark, false).Bg
									background = fmt.Sprintf("#%02x%02x%02x", defaultBackground.R, defaultBackground.G, defaultBackground.B)
								}
								ui.Box(c).Size(px(t, 24), px(t, 16)).Radius(px(t, 4)).Background(ui.Hex(background)).Border(hairline, k.Line).Center().Shrink(0).Children(func() {
									ui.Box(c).Size(px(t, 7), px(t, 7)).Radius(px(t, 3.5)).Background(ui.Hex(preset.Accent)).Shrink(0)
								})
								ui.Text(c, preset.Name).FontSize(px(t, fsMicro)).TextColor(k.Text2).SingleLine().Shrink(0)
							})
							if button.Clicked() {
								actions.setPaletteColors(preset.Accent, preset.Background)
							}
						}
					})
					resetColors := func() {
						if local.colorTarget == paletteTargetBackground {
							actions.setPaletteColors(state.Palette, "")
							return
						}
						actions.setPaletteColors(state.DefaultPalette, state.Background)
					}
					reset := func() {
						if local.colorTarget == paletteTargetBackground {
							if quietButton(c.Key("palette-reset-background"), icons.Refresh, i18n.T("Reset background")).Disabled(state.Background == "").Clicked() {
								resetColors()
							}
							return
						}
						if quietButton(c.Key("palette-reset"), icons.Refresh, i18n.T("Reset color")).Disabled(state.Palette == state.DefaultPalette).Clicked() {
							resetColors()
						}
					}
					reset()
					if segmented(c.Key("palette-target"), &local.colorTarget, title, i18n.T("Background colour")).Label(title).Changed() && local.colorPanelNative {
						openPanel()
					}
					if !local.colorPanelNative {
						color := &local.colorPalette
						pickerTitle := title
						if local.colorTarget == paletteTargetBackground {
							color = &local.colorBackground
							pickerTitle = i18n.T("Background colour")
						}
						picker := ui.OpaqueColorPicker(c.Key("theme-color"), color, reset).Width(px(t, 246)).Label(pickerTitle)
						if picker.Changed() {
							choose(*color)
						}
					}
				})
				ui.Column(c).Basis(px(t, 158)).Grow(1).Gap(px(t, sp2)).Label(i18n.T("Preview")).Children(func() {
					paletteAccentPreview(c, state.Palette, state.Background, false, false, i18n.T("Light"))
					paletteAccentPreview(c, state.Palette, state.Background, true, false, i18n.T("Dark"))
					paletteAccentPreview(c, state.Palette, state.Background, true, true, i18n.T("Pure black"))
				})
			})
		})
		if panel.Valid() {
			panel.Padding(px(t, sp2), 0, 0)
		}
	})
}

func paletteAccentPreview(c *ui.Context, accent, background string, dark, black bool, label string) {
	t := c.Theme()
	k := paletteTokensFor(accent, background, dark, black)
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

func colourStrip(c *ui.Context, current string, choose func(string)) {
	t := c.Theme()
	// Use the studio's continuous strip with individually focusable targets.
	width, height := px(t, 270), px(t, 81)
	ui.Column(c).Size(width, height).Radius(px(t, 8)).Clip().Shrink(0).Children(func() {
		ui.Image(c, sharePaletteBitmap()).Absolute().Left(0).Top(0).Size(width, height).PassThrough()
		for row, colors := range shareStudioPalette {
			for col, hex := range colors {
				selected := strings.EqualFold(current, hex)
				button := ui.ButtonBase(c.Key(hex)).Absolute().Left(float32(col)*width/10).Top(float32(row)*height/3).Size(width/10, height/3).Center().Label(hex).Tooltip(hex).Checked(selected)
				if selected {
					button.Children(func() {
						ui.Box(c).Size(px(t, 23), px(t, 23)).Radius(px(t, 4)).
							Background(ui.RGBA(255, 255, 255, .08)).
							Border(px(t, 1.75), ui.RGBA(255, 255, 255, .95)).
							InsetShadow(0, 0, 0, hairline, ui.RGBA(0, 0, 0, .22)).
							Shadow(0, 0, 0, hairline, ui.RGBA(0, 0, 0, .38)).
							Shadow(0, 1, 3, 0, ui.RGBA(0, 0, 0, .28)).PassThrough()
					})
				}
				if button.Clicked() {
					choose(strings.ToLower(hex))
				}
			}
		}
	})
}

func palettePreview(c *ui.Context, theme *ui.Theme, alpha float32, label string) {
	t := c.Theme()
	k := tok(theme)
	radius := px(t, radiusControl)
	ui.Column(c.Key(label)).Basis(px(t, 144)).Grow(1).Height(px(t, 82)).Padding(px(t, sp2)).Gap(px(t, sp2)).
		Radius(px(t, radiusCard)).Border(hairline, k.PopLine).Background(k.Bg).Clip().Children(func() {
		ui.Text(c, label).FontSize(px(t, fsMicro)).FontWeight(600).TextColor(k.Text2).SingleLine()
		// A soft backdrop gives the glass something to blur at small sizes.
		ui.Column(c).Height(px(t, 42)).Children(func() {
			ui.Box(c).Absolute().Left(-px(t, sp2)).Right(-px(t, sp2)).Top(-px(t, sp1)).Bottom(-px(t, sp2)).
				LinearGradient(ui.LinearGradient{Angle: 120, Stops: []ui.GradientStop{
					{At: 0, Color: k.Bg},
					{At: .34, Color: k.Ink(.04).Over(k.Bg)},
					{At: .42, Color: k.Ink(.22).Over(k.Bg)},
					{At: .64, Color: k.Ink(.08).Over(k.Bg)},
					{At: 1, Color: k.Bg},
				}})
			bar := ui.Box(c).Absolute().Left(px(t, 4)).Right(px(t, 4)).Top(px(t, 4)).Height(px(t, 34))
			bar.Children(func() {
				c.SetTheme(theme)
				if !c.Preferences().ReduceTransparency && alpha < 1 {
					ui.Box(c).Absolute().Fill().Radius(radius).Material(glass.Blur{Radius: 5})
				}
				face := ui.Row(c).Absolute().Left(0).Right(0).Top(0).Bottom(0).Padding(0, px(t, sp2)).Gap(px(t, 5)).AlignItems(ui.Center)
				faceStyle(c, face, radius, alpha).Children(func() {
					ui.Icon(c, icons.VoxtTranscribe.Bold).Size(px(t, 12), px(t, 12)).TextColor(k.Text70).Shrink(0)
					ui.Text(c, i18n.T("Transcribe")).FontSize(px(t, fsMicro)).FontWeight(600).TextColor(k.Text).SingleLine().Ellipsis("…").MinWidth(0).Grow(1)
					ui.Box(c).Size(px(t, 19), px(t, 19)).Shrink(0).Radius(px(t, 5)).Background(k.Accent).Center().Children(func() {
						ui.Box(c).Size(px(t, 7), px(t, 7)).Radius(px(t, 1.5)).Background(k.OnAccent)
					})
				})
				c.SetTheme(t)
			})
		})
	})
}
