package main

// Exporting the history: the page's Export… dialog and the row in History settings.

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func histExportTextRow(c *ui.Context, state *historySettingsViewState, actions historySettingsActions, local *historySettingsLocalUI) {
	t := c.Theme()
	settingRow(c, "hist-set-text", i18n.T("Export text"), "", func() {
		if !slices.Contains(state.TextScopes, local.textScope) {
			local.textScope = state.TextScope
		}
		if !slices.Contains(state.TextFormats, local.textFormat) {
			local.textFormat = state.TextFormat
		}
		ui.Select(c.Key("hist-set-text-scope"), &local.textScope, state.TextScopes).Label(i18n.T("Which entries")).Width(px(t, 150)).Shrink(1).MinWidth(px(t, 100))
		ui.Select(c.Key("hist-set-text-format"), &local.textFormat, state.TextFormats).Label(i18n.T("Format")).Width(px(t, 110)).Shrink(0)
		if ui.Button(c.Key("hist-set-text-go"), i18n.T("Export")).Label(i18n.T("Export text")).Disabled(state.TextBusy).Clicked() {
			format := historyTextMarkdown
			if local.textFormat == "JSONL" {
				format = historyTextJSONL
			}
			shown := len(state.TextScopes) > 1 && local.textScope == state.TextScopes[1]
			actions.exportShownHistoryText(shown, format)
		}
	})
}

// historyExportLocalUI is what the Export… dialog has chosen.
type historyExportLocalUI struct {
	format     int // 0 Markdown, 1 JSON Lines
	recordings bool
}

func historyExportDialog(c *ui.Context, actions historyActions, local *historyLocalUI) {
	if !local.exporting {
		return
	}
	t := c.Theme()
	dialogFrame(c, "hist-export", &local.exporting, i18n.T("Export history"), "", 420, func() {
		ui.Column(c).Gap(px(t, sp4)).Children(func() {
			segmentedSome(c, &local.export.format, []string{"Markdown", "JSON Lines"}, nil, nil).Label(i18n.T("Format"))
			checkbox(c.Key("recordings"), &local.export.recordings, i18n.T("With the recordings"))
		})
	}, func() {
		ui.Spacer(c)
		if ui.Button(c.Key("cancel"), i18n.T("Cancel")).Clicked() {
			local.exporting = false
		}
		if primaryButton(c.Key("go"), i18n.T("Export")).Clicked() {
			local.exporting = false
			format := historyTextMarkdown
			if local.export.format == 1 {
				format = historyTextJSONL
			}
			actions.exportHistory(format, local.export.recordings)
		}
	})
}
