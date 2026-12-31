package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/markdown"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type updatesLocalUI struct {
	autoCheck   bool
	autoInstall bool
	beta        bool
	relOpen     bool
	relMD       markdown.Options
}

func updateSettingsSection(c *ui.Context, state updatesViewState, version string, actions updatesActions, local *updatesLocalUI) {
	settingGroup(c, "", func() {
		note := state.CheckDescription
		if !state.Available {
			note = i18n.T("This version does not update automatically.")
		}
		settingRowNote(c, "about-update", i18n.T("Voxt %s", version), note, func() {
			switch {
			case state.BundleUpdated:
				if primaryButton(c.Key("about-relaunch"), i18n.T("Restart to update")).Clicked() {
					actions.relaunch()
				}
			case state.Available:
				if ui.Button(c.Key("about-update"), i18n.T("Check now")).Clicked() {
					actions.checkForUpdates()
				}
			}
		})
		if !state.Available || !state.Known || !state.Enabled {
			return
		}
		title := i18n.T("Check for updates every day")
		settingRow(c, "about-update-auto", title, "", func() {
			if toggle(c.Key("about-update-auto-switch"), &local.autoCheck).Label(title).Changed() {
				actions.setAutoCheck(local.autoCheck)
			}
		})
		if !state.CheckOnly {
			title := i18n.T("Install updates without asking")
			settingRow(c, "about-update-install", title, i18n.T("Voxt asks only to restart."), func() {
				if toggle(c.Key("about-update-install-switch"), &local.autoInstall).Label(title).Disabled(!local.autoCheck).Changed() {
					actions.setAutoInstall(local.autoInstall)
				}
			})
		}
		title = i18n.T("Get beta versions")
		settingRowNote(c, "about-update-beta", title, state.BetaNote, func() {
			if toggle(c.Key("about-update-beta-switch"), &local.beta).Label(title).Changed() {
				actions.setBeta(local.beta)
			}
		})
	})
	if state.CheckOnly && state.Known && state.Enabled {
		caption(c, i18n.Platform("Voxt does not install updates itself: install a new version from its disk image, or with brew upgrade --cask voxt.", "Voxt checks for Windows installers on GitHub. You choose when to install."))
	}
	if state.Preview {
		if state.PreviewRelease != "" {
			t := c.Theme()
			caption(c, state.PreviewSummary)
			ui.Row(c.Key("preview-build")).Gap(px(t, sp3)).AlignItems(ui.Center).Wrap().Children(func() {
				if ui.Button(c.Key("preview-copy"), i18n.T("Copy build information")).Clicked() {
					actions.copyHistoryText(state.PreviewCopy)
				}
				ui.Link(c.Key("preview-release"), i18n.T("Release notes"), state.PreviewRelease).FontSize(px(t, fsCaption))
				ui.Link(c.Key("preview-feedback"), i18n.T("Report an issue"), "https://github.com/sgl-project/sglang-omni/issues/7231").FontSize(px(t, fsCaption))
			})
		}
		caption(c, i18n.T("Local preview with its own library and credentials. Quit the other Voxt before using global shortcuts."))
	}
	projectActivitySection(c, state.Activity, state.BundledMLX, actions)
}

// releaseDialog is Check for Updates…'s dialog: checking, then the new
// version, up to date, or the failure. Escape, × and Cancel close it.
func releaseDialog(c *ui.Context, state releaseViewState, actions releaseActions, local *updatesLocalUI) {
	if !local.relOpen || !state.Available {
		return
	}
	t := c.Theme()
	dialogFrame(c, "release", &local.relOpen, state.Title, state.Subtitle, 520, func() {
		switch {
		case !state.Done:
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				ui.Spinner(c).Size(px(t, 16), px(t, 16))
				caption(c, i18n.T("Looking for the newest release on GitHub."))
			})
		case state.ErrorText != "":
			ui.Text(c, state.ErrorText).Selectable()
		case state.Newer:
			if state.Notes != "" {
				if state.ReadingFont != "" {
					local.relMD.Theme = &markdown.Theme{Font: state.ReadingFont}
				} else {
					local.relMD.Theme = nil
				}
				markdown.View(c, state.Notes, &local.relMD)
			}
			if state.SHA256 != "" {
				caption(c, i18n.T("Check the Windows installer’s SHA-256 before opening it."))
				ui.Text(c.Key("release-digest"), state.SHA256).Font("monospace").FontSize(px(t, fsCaption)).Selectable()
			} else {
				caption(c, i18n.Platform("Download gets it from GitHub. With Homebrew, run brew upgrade --cask voxt instead.", "Download gets the Windows installer from GitHub."))
			}
		}
	}, func() {
		ui.Spacer(c)
		switch {
		case !state.Done:
			if ui.Button(c.Key("release-cancel"), i18n.T("Cancel")).Clicked() {
				local.relOpen = false
			}
		case state.ErrorText != "":
			if ui.Button(c.Key("release-cancel"), i18n.T("Cancel")).Clicked() {
				local.relOpen = false
			}
			if primaryButton(c.Key("release-retry"), i18n.T("Try again")).Clicked() {
				actions.checkReleasesNow()
			}
		case state.Newer:
			if ui.Button(c.Key("release-later"), i18n.T("Later")).Clicked() {
				local.relOpen = false
			}
			if primaryButton(c.Key("release-download"), i18n.T("Download")).Clicked() {
				local.relOpen = false
				actions.downloadRelease(state.Download)
			}
		default:
			if primaryButton(c.Key("release-ok"), i18n.T("Done")).Clicked() {
				local.relOpen = false
			}
		}
	})
}

// sidebarUpdateControl is the update action at the foot of the sidebar:
// a translucent tinted bar in the expanded sidebar (or solid accent once
// installed and waiting to restart), and a circular icon button in the
// collapsed icon rail.
func sidebarUpdateControl(c *ui.Context, state *sidebarUpdateViewState, actions sidebarUpdateActions, rail bool) {
	if state == nil {
		return
	}
	t := c.Theme()
	k := tok(t)
	ic := icons.DownloadMinimalistic
	fg := k.AccentInk
	var bg, border ui.Color
	if state.Ready {
		ic = icons.Refresh
		fg = k.OnAccent
	}
	var b ui.Element
	if rail {
		b = ui.ButtonBase(c.Key("sidebar-update-rail")).
			Size(px(t, 32), px(t, 32)).
			Radius(px(t, 999)).
			Center().
			Shrink(0).
			Label(state.Label).
			Tooltip(state.Tooltip)
	} else {
		b = ui.ButtonBase(c.Key("sidebar-update-bar")).
			FillWidth().
			Padding(px(t, 7), px(t, 10)).
			Gap(px(t, sp2)).
			Radius(px(t, radiusControl)).
			AlignItems(ui.Center).
			Justify(ui.Start).
			Shrink(0).
			Label(state.Label).
			Tooltip(state.Tooltip)
	}
	if state.Ready {
		bg = k.Accent
		switch {
		case b.Pressed():
			bg = k.AccentPressed
		case b.Hovered():
			bg = k.AccentHover
		}
		border = ui.Color{}
	} else {
		bg = k.AccentSoft
		switch {
		case b.Pressed():
			bg = k.Accent.Alpha(.30)
		case b.Hovered():
			bg = k.Accent.Alpha(.24)
		}
		border = k.Accent.Alpha(0.24)
	}
	b.Background(bg).Border(1, border)
	b.Children(func() {
		if rail {
			ui.Icon(c, ic.Linear).Size(px(t, 16), px(t, 16)).TextColor(fg)
			return
		}
		ui.Icon(c, ic.Linear).Size(px(t, 15), px(t, 15)).TextColor(fg).Shrink(0)
		ui.Text(c, state.Label).FontSize(px(t, fsCaption)).FontWeight(600).TextColor(fg).SingleLine().Ellipsis("…").Grow(1).MinWidth(0)
	})
	if b.Clicked() {
		if state.Ready {
			actions.relaunch()
		} else {
			actions.checkForUpdates()
		}
	}
}
