package main

// The words Voxt learned and has not added yet, above the list of words.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	suggestionRowsShown  = 5
	suggestionRowsHeight = 240
)

func suggestionsSection(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI) {
	if len(state.Suggestions) == 0 {
		return
	}
	t := c.Theme()
	list := state.Suggestions
	if !local.allSuggestions {
		list = list[:min(len(list), suggestionRowsShown)]
	}
	ui.Column(c.Key("dict-suggestions")).Shrink(0).Children(func() {
		ui.Row(c).AlignItems(ui.Start).Gap(px(t, sp1)).Children(func() {
			listTitle(c, i18n.T("Learned from your fixes"))
			infoTip(c, i18n.T("Voxt suggests a word when you correct one it wrote, or when it finds one in your history. Nothing is added until you click Add.")).Shrink(0)
			if len(list) < state.SuggestionCount && ghostButton(c.Key("dict-suggest-all"), i18n.T("All (%d)", state.SuggestionCount)).Clicked() {
				local.allSuggestions = true
			}
		})
		groupCard(c).Children(func() {
			dictColumns(c)
			ui.Scroll(c.Key("dict-suggest-rows")).MaxHeight(px(t, suggestionRowsHeight)).Children(func() {
				ui.Column(c).Padding(0, px(t, sp1), px(t, sp1)).Children(func() {
					for _, suggestion := range list {
						suggestionRow(c, suggestion, actions)
					}
				})
			})
		})
	})
}

func suggestionRow(c *ui.Context, suggestion dictionarySuggestionViewState, actions dictionaryActions) {
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("suggest-"+suggestion.Key)).MinHeight(px(t, dictRowH)).Padding(px(t, 5), px(t, 10)).Gap(px(t, 10)).AlignItems(ui.Center).Children(func() {
		truncText(c, suggestion.Term).FontWeight(600).Width(px(t, dictWordW)).Shrink(0)
		ui.Row(c).Grow(1).MinWidth(0).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
			if suggestion.HeardText != "" {
				heardChip(c, []ui.Span{{Text: suggestion.HeardText}}, suggestion.HeardText)
			}
			tintChip(c, i18n.T("New"), k.Success).Tooltip(suggestion.SourceText)
		})
		if ghostButton(c.Key("suggest-ignore-"+suggestion.Key), i18n.T("Ignore")).Label(i18n.T("Ignore %s", suggestion.Term)).Shrink(0).Clicked() {
			actions.dismissSuggestion(suggestion.Key)
		}
		if ghostButton(c.Key("suggest-edit-"+suggestion.Key), i18n.T("Edit…")).Label(i18n.T("Edit %s first, then add it", suggestion.Term)).Shrink(0).Clicked() {
			actions.editDictionarySuggestion(suggestion.Key)
		}
		if ui.Button(c.Key("suggest-add-"+suggestion.Key), i18n.T("Add")).Label(i18n.T("Add %s to the dictionary", suggestion.Term)).Shrink(0).Clicked() {
			actions.acceptDictionarySuggestion(suggestion.Key)
		}
	})
}
