package main

// Settings → Appearance: the theme and its accent, the recording bar
// (settings_overlay.go), and the text and the sidebar.

import (
	"strings"

	"github.com/egoist/mygo/plugins/glass"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type settingsAppearanceLocalUI struct {
	theme           int
	cardMaterial    int
	scale           int
	font            int
	reduceMotion    bool
	sidebar         []sidebarSetting
	sidebarOpen     bool
	featureControls bool

	colorEditorOpen, cardEditorOpen bool
}

func appearanceSettings(c *ui.Context, state settingsAppearanceViewState, actions settingsAppearanceActions, local *settingsAppearanceLocalUI, opacity float64) {
	settingGroup(c, "", func() {
		settingRow(c, "theme", i18n.T("Theme"), "", func() {
			if segmented(c.Key("theme-seg"), &local.theme, state.ThemeOptions...).Label(i18n.T("Theme")).Changed() {
				actions.setTheme(state.ThemeValues[local.theme])
			}
		})
		alpha := layout.FaceAlpha(opacity)
		paletteSettings(c, state, alpha, &local.colorEditorOpen, &local.cardEditorOpen, i18n.T("Accent colour"),
			i18n.T("Buttons, switches and links"), state.Palette, state.DefaultPalette, actions.setPaletteColor)
		paletteSettings(c, state, alpha, &local.cardEditorOpen, &local.colorEditorOpen, i18n.T("Card tint"),
			i18n.T("Tints floating cards only"), state.CardTint, "", actions.setCardTint)
		settingRow(c, "card-material", i18n.T("Card material"), i18n.T("Opaque or frosted session cards"), func() {
			if segmented(c.Key("card-material-seg"), &local.cardMaterial, state.CardMaterialOptions...).Label(i18n.T("Card material")).Changed() {
				actions.setCardMaterial(state.CardMaterialValues[local.cardMaterial])
			}
		})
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
