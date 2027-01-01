package main

// Settings → Models and Settings → LLM services share this page. Provider
// cards keep their existing editing, testing and Apply to intents.

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func modelsSettingsSection(c *ui.Context, state *settingsModelsViewState, actions settingsDialogActions, local *modelsLocalUI) {
	onboardingBackBar(c, state.BackBar, actions)
	if state.TaskModelHint != "" {
		caption(c, state.TaskModelHint)
	}
	models := &state.Models
	width := settingsSectionWidth(c) - 2*px(c.Theme(), sp3)
	settingGroup(c, i18n.T("LLM"), func() {
		groupBlock(c, func() { remoteProviderCards(c, &state.Services, actions, width) })
		services := configuredServices(&state.Services)
		if len(services) == 0 {
			caption(c, i18n.T("Rewrite and Translate need one. Voxt sends it text, never your audio"))
		}
		if len(services) > 1 {
			value := i18n.T("Never switches")
			if order := state.Fallback.Order; len(order) > 1 {
				names := make([]string, len(order))
				for index, row := range order {
					names[index] = row.Name
				}
				value = strings.Join(names, i18n.T(", "))
			}
			navRowTip(c, "models-order", i18n.T("Backup models"), i18n.T("If a feature’s language model fails or cannot be opened, Voxt asks the next one here, in this order, and finishes what you were doing. For Transcribe, Translate and Rewrite, not for meetings or SGLive. A backup model gets the same content. Voxt does not switch when your ChatGPT plan is used up."), value,
				func() { local.orderOpen = !local.orderOpen })
			if local.orderOpen {
				groupBlock(c, func() { llmOrderList(c, state.Fallback, actions, &local.order) })
			}
		}
	})
	if models.NoRuntimeText != "" {
		pageNotice(c, "models-no-runtime", noticeWarn, i18n.T("Speech models can’t run here"), models.NoRuntimeText, nil)
	}
	settingGroup(c, i18n.T("Speech models"), func() {
		modelCards(c, models.ASR, actions, local)
		if models.Dictation != nil {
			modelCard(c, *models.Dictation, actions, local)
		}
		groupBlock(c, func() { remoteProviderCards(c, &state.RemoteCards, actions, width) })
		keepModelsLoaded(c, &models.Advanced, actions, local)
		keepModelsResident(c, &models.Advanced, actions)
	})
	if models.ShowLLM {
		settingGroup(c, i18n.T("Language models no longer used"), func() {
			groupBlock(c, func() { caption(c, i18n.T("Voxt no longer uses these. Delete them to free up space.")) })
			modelCards(c, models.LLM, actions, local)
		})
	}
}

// configuredServices are the services the user set up.
func configuredServices(cards *remoteCardsViewState) []remoteProviderCardState {
	var services []remoteProviderCardState
	for _, group := range cards.Groups {
		for _, card := range group.Cards {
			if card.Configured {
				services = append(services, card)
			}
		}
	}
	return services
}
