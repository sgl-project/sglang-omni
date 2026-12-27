package main

// M082 is a local App prototype, not a production pull request. Both model
// entries render this page so the screenshots compare like with like.

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const modelPagePrototypeEnabled = true

func modelPagePrototypeCustomServices(state *remoteCardsViewState) remoteCardsViewState {
	filtered := *state
	filtered.Groups = nil
	for _, group := range state.Groups {
		var cards []remoteProviderCardState
		for _, card := range group.Cards {
			if strings.HasPrefix(card.ID, "custom") {
				cards = append(cards, card)
			}
		}
		if len(cards) > 0 {
			group.Cards = cards
			filtered.Groups = append(filtered.Groups, group)
		}
	}
	return filtered
}

type modelPagePrototypeActions struct {
	settingsDialogActions
	local *modelsLocalUI
}

func (a modelPagePrototypeActions) openRemoteProvider(_, id string) {
	a.local.prototypeProvider = id
}

func modelPagePrototypeSection(c *ui.Context, state *settingsModelsViewState, actions settingsDialogActions, local *modelsLocalUI) {
	onboardingBackBar(c, state.BackBar, actions)
	settingGroup(c, i18n.T("LLM"), func() {
		cards := modelPagePrototypeActions{settingsDialogActions: actions, local: local}
		prototypeServices := modelPagePrototypeCustomServices(&state.Services)
		remoteProviderCards(c, &prototypeServices, cards, settingsSectionWidth(c)-2*px(c.Theme(), sp3))
		if local.prototypeProvider != "" {
			modelPagePrototypeEditor(c, local)
		}
		services := configuredServices(&prototypeServices)
		if len(services) > 1 {
			value := i18n.T("Never switches")
			if order := state.Fallback.Order; len(order) > 1 {
				names := make([]string, len(order))
				for index, row := range order {
					names[index] = row.Name
				}
				value = strings.Join(names, i18n.T(", "))
			}
			navRow(c, "prototype-backups", i18n.T("Backup services"),
				i18n.T("Try backups in your order. Each service receives the same text."), value,
				func() { local.orderOpen = !local.orderOpen })
			if local.orderOpen {
				groupBlock(c, func() { llmOrderList(c, state.Fallback, actions, &local.order) })
			}
		}
	})
	settingGroup(c, i18n.T("Speech models"), func() {
		modelCards(c, state.Models.ASR, actions, local)
		if state.Models.Dictation != nil {
			modelCard(c, *state.Models.Dictation, actions, local)
		}
	})
}

func modelPagePrototypeEditor(c *ui.Context, local *modelsLocalUI) {
	fillCard(c.Key("prototype-inline-editor")).Children(func() {
		sectionTitleText(c, i18n.T("Edit service"))
		fieldInfo(c, i18n.T("API key"), "", func() {
			input := ui.TextInput(c.Key("prototype-key"), &local.prototypeKey).Label(i18n.T("API key"))
			input.Password()
		})
		fieldInfo(c, i18n.T("Address"), "", func() {
			ui.TextInput(c.Key("prototype-endpoint"), &local.prototypeEndpoint).Label(i18n.T("Address"))
		})
		fieldInfo(c, i18n.T("Model ID"), "", func() {
			ui.TextInput(c.Key("prototype-model"), &local.prototypeModel).Label(i18n.T("Model ID"))
		})
		caption(c, i18n.T("Advanced: thinking, API format and extra request parameters"))
		ui.Row(c.Key("prototype-editor-actions")).Gap(px(c.Theme(), sp2)).Children(func() {
			ui.Button(c.Key("prototype-test"), i18n.T("Test connection"))
			ui.Button(c.Key("prototype-save"), i18n.T("Save"))
		})
	})
}
