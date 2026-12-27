package main

// The cards of Settings → Speech models. All catalogue, family, download and
// feature-selection decisions live in models_view_state.go.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type modelsLocalUI struct {
	modelAsk     string
	modelAskFree int64
	modelShared  *sharedDelete
	netOpen      bool
	netForm      networkForm
	netWas       networkForm
	modelKeepSel string
	modelKeepFor string
	modelOpen    string // the speech model whose details show
	orderOpen    bool   // If one fails shows its list
	order        ui.ListState
	onlineOpen   bool // the online speech services show
	assign       modelAssignmentLocalUI

	// M082 prototype only: the selected card's inline editor.
	prototypeProvider string
	prototypeEndpoint string
	prototypeModel    string
	prototypeKey      string
}

func modelCards(c *ui.Context, cards []modelCardViewState, actions modelsActions, local *modelsLocalUI) {
	for _, model := range cards {
		modelCard(c, model, actions, local)
	}
}

// modelCard is a family's models, each a row of the group it is in: its
// size and what uses it, how it is doing, and its actions behind a click.
func modelCard(c *ui.Context, model modelCardViewState, actions modelsActions, local *modelsLocalUI) {
	for _, row := range model.Rows {
		if row.Languages == "" { // a family says it once
			row.Languages = model.Languages
		}
		if !settingsSearchShows(row.Name, model.FamilyName) {
			continue
		}
		note := row.SizeText
		if row.Used != "" {
			note = i18n.T("%s. %s", note, row.Used)
		}
		navRowMark(c, "model-"+row.ID, row.Name, note, row.StatusText, nil, func() {
			if local.modelOpen == row.ID {
				local.modelOpen = ""
			} else {
				local.modelOpen = row.ID
			}
		})
		if row.Progress != nil || row.Error != nil {
			groupBlock(c.Key("model-progress-"+row.ID), func() { modelProgress(c, "model-err", row.ID, row.Progress, row.Error, actions) })
		}
		if local.modelOpen == row.ID {
			groupBlock(c.Key("model-detail-"+row.ID), func() { modelDetail(c, row, actions) })
		}
	}
}

func modelDetail(c *ui.Context, row modelRowViewState, actions modelsActions) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
			for _, text := range []string{row.Languages, row.FamilyText} {
				if text != "" {
					caption(c, text)
				}
			}
		})
		ui.Row(c.Key("actions")).Gap(px(t, sp2)).Shrink(0).Children(func() { modelActions(c, row.Actions, actions) })
	})
	if row.Draft != nil {
		draftRow(c, row.Draft, actions)
	}
}

func modelProgress(c *ui.Context, key, modelID string, progress *modelProgressViewState, downloadError *modelErrorViewState, actions modelsActions) {
	if progress != nil {
		ui.Progress(c, progress.Fraction).Label(progress.Label)
	}
	if downloadError != nil {
		notice(c, key, noticeError, downloadError.Message, downloadError.Detail, func() {
			if ui.Button(c.Key("retry"), downloadError.RetryLabel).Clicked() {
				actions.downloadModel(modelID)
			}
		}, nil)
	}
}

func modelActions(c *ui.Context, actions []modelActionViewState, intents modelsActions) {
	for _, action := range actions {
		clicked := false
		switch action.Kind {
		case modelActionDelete, modelActionDiscard, modelActionAssign:
			clicked = ghostButton(c.Key(string(action.Kind)), action.Label).Label(action.AccessibilityLabel).Disabled(action.Disabled).Clicked()
		case modelActionDownload:
			clicked = secondaryIconButton(c.Key(string(action.Kind)), icons.DownloadMinimalistic, action.Label).Label(action.AccessibilityLabel).Disabled(action.Disabled).Clicked()
		default:
			clicked = ui.Button(c.Key(string(action.Kind)), action.Label).Label(action.AccessibilityLabel).Disabled(action.Disabled).Clicked()
		}
		if !clicked {
			continue
		}
		switch action.Kind {
		case modelActionCancel:
			intents.cancelModel(action.ModelID)
		case modelActionDelete:
			intents.askDeleteModel(action.ModelID)
		case modelActionDiscard:
			intents.discardModelDownload(action.ModelID)
		case modelActionUse:
			intents.useModel(action.ModelID)
		case modelActionAssign:
			intents.openModelAssignment(action.ModelKind, action.ModelID)
		case modelActionDownload:
			intents.downloadModel(action.ModelID)
		}
	}
}

func draftRow(c *ui.Context, draft *modelDraftViewState, actions modelsActions) {
	t := c.Theme()
	colors := tok(t)
	ui.Row(c.Key("draft")).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Wrap().Children(func() {
				ui.Text(c, i18n.T("Speed-up model"))
				infoTip(c.Key("how"), draft.Help)
				if draft.Installed {
					statusMark(c, icons.CheckCircle, colors.Success, i18n.T("Installed"))
				}
			})
			caption(c.Key("size"), draft.SizeText)
		})
		ui.Row(c.Key("actions")).Gap(px(t, sp2)).Shrink(0).AlignItems(ui.Center).Children(func() {
			modelActions(c, draft.Actions, actions)
		})
	})
	if draft.Progress != nil || draft.Error != nil {
		ui.Column(c.Key("draft-progress")).Children(func() {
			modelProgress(c, "draft-err", draft.ModelID, draft.Progress, draft.Error, actions)
		})
	}
}
