package main

// Settings → About (诊断与关于; AudioSmith's, for VoxtNew): versions
// and the machine, a self-check, diagnostic reports and legal notices.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func aboutDetails(c *ui.Context) {
	t := c.Theme()
	ui.Column(c.Key("about-legal")).Gap(px(t, sp1)).Shrink(0).Children(func() {
		caption(c, i18n.T("Copyright © 2026 the SGLang-Omni Team."))
		caption(c, i18n.T("Voxt is licensed under the Apache License 2.0 and comes with no warranty."))
		caption(c, i18n.T("Icons: Solar by 480 Design, under CC BY 4.0 (@iconify-json/solar %s).", icons.SolarVersion))
		ui.Row(c.Key("about-licence")).Gap(px(t, sp3)).AlignItems(ui.Center).Wrap().Children(func() {
			ui.Link(c.Key("about-licence-apache"), i18n.T("Licence"), licenceURL).FontSize(px(t, fsCaption))
			ui.Link(c.Key("about-licence-source"), i18n.T("Source code"), sourceURL).FontSize(px(t, fsCaption))
			ui.Link(c.Key("about-licence-notices"), i18n.T("Third-party notices"), noticeURL).FontSize(px(t, fsCaption))
			ui.Link(c.Key("about-licence-icons"), i18n.T("Icon licence"), "https://creativecommons.org/licenses/by/4.0/").FontSize(px(t, fsCaption))
		})
	})
}

func aboutDiagnostics(c *ui.Context, state settingsAboutViewState, actions settingsAboutActions, logs func()) {
	settingGroup(c, i18n.T("Help"), func() {
		title := i18n.T("Report a problem")
		settingRow(c, "about-bug", title, i18n.T("Checks your microphone, models, permissions and LLM service. You see it all before it’s sent"), func() {
			if ui.Button(c.Key("about-bug"), i18n.T("Report…")).Clicked() {
				actions.openReport()
			}
		})
		aboutReportDialog(c, state, actions)
		logs()
	})
}

// aboutReportDialog shows what a report would send, before GitHub opens.
func aboutReportDialog(c *ui.Context, state settingsAboutViewState, actions settingsAboutActions) {
	if state.Report == "" {
		return
	}
	t := c.Theme()
	open := true
	dialogFrame(c, "about-report", &open, i18n.T("Report a problem"), "", 560, func() {
		ui.Text(c, i18n.T("This goes into a public GitHub issue. Read it first: the log can name your apps and, if you turned that on, hold what you said. You can change anything before you submit")).LineHeight(1.45)
		ui.Scroll(c.Key("about-report-text")).MaxHeight(px(t, 280)).Children(func() {
			fillCard(c).Padding(px(t, sp3)).Children(func() {
				ui.Text(c, state.Report).Font("monospace").FontSize(px(t, fsCaption)).LineHeight(1.5).Selectable()
			})
		})
	}, func() {
		if state.SelfChecking {
			ui.Spinner(c)
			caption(c, i18n.T("Checking…"))
		}
		ui.Spacer(c)
		if ui.Button(c.Key("about-report-cancel"), i18n.T("Cancel")).Clicked() {
			open = false
		}
		if primaryButton(c.Key("about-report-go"), i18n.T("Continue on GitHub")).Disabled(state.SelfChecking).Clicked() {
			actions.reportBug(c.Services())
		}
	})
	if !open {
		actions.closeReport()
	}
}
