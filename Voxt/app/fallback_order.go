package main

// If one fails (Settings → AI and speech): the AI services asked one after
// another when a feature's own fails, in the user's order. One left is no
// switching at all (settings' Models.LLMSwitch, LLMOrder, LLMSkip).

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type fallbackViewState struct {
	Order []remoteOrderRow            `json:"order,omitempty"`
	Rest  []settingsLanguageViewState `json:"rest,omitempty"` // not asked; Add puts one last
}

func buildFallbackViewState(models []local.Model, prefs settings.Models) fallbackViewState {
	state := fallbackViewState{}
	asked := fallbackOrder(models, prefs)
	for i, m := range asked {
		state.Order = append(state.Order, remoteOrderRow{ID: m.ID, Name: m.Name, Up: i > 0, Down: i < len(asked)-1})
	}
	for _, m := range models {
		if !slices.ContainsFunc(asked, func(other local.Model) bool { return other.ID == m.ID }) {
			state.Rest = append(state.Rest, settingsLanguageViewState{Code: m.ID, Label: m.Name})
		}
	}
	return state
}

// fallbackOrder are the services in the list: with switching off, the first.
func fallbackOrder(models []local.Model, prefs settings.Models) []local.Model {
	asked := slices.DeleteFunc(orderedModels(models, prefs.LLMOrder), func(m local.Model) bool { return slices.Contains(prefs.LLMSkip, m.ID) })
	if !prefs.LLMSwitch {
		asked = asked[:min(1, len(asked))]
	}
	return asked
}

// setFallback makes ids the list, in that order.
func setFallback(prefs *settings.Models, models []local.Model, ids []string) {
	prefs.LLMOrder, prefs.LLMSwitch, prefs.LLMSkip = ids, len(ids) > 1, nil
	for _, m := range models {
		if !slices.Contains(ids, m.ID) {
			prefs.LLMSkip = append(prefs.LLMSkip, m.ID)
		}
	}
}

func (a *app) fallbackModel() fallbackViewState {
	return buildFallbackViewState(a.installed(local.LLM), a.prefs.Models)
}

// changeFallback saves the list as change makes it.
func (a *app) changeFallback(change func(ids []string) []string) {
	models := a.installed(local.LLM)
	a.updateSettings(func(s *settings.Settings) {
		var ids []string
		for _, m := range fallbackOrder(models, s.Models) {
			ids = append(ids, m.ID)
		}
		setFallback(&s.Models, models, change(ids))
	})
}

// moveLLM moves service id by places in the order (an arrow: 1, a drag: any).
func (a *app) moveLLM(id string, by int) {
	a.changeFallback(func(ids []string) []string {
		i := slices.Index(ids, id)
		if i < 0 || i+by < 0 || i+by >= len(ids) {
			return ids
		}
		return slices.Insert(slices.Delete(ids, i, i+1), i+by, id)
	})
}

func (a *app) setLLMAsked(id string, on bool) {
	a.changeFallback(func(ids []string) []string {
		ids = slices.DeleteFunc(ids, func(other string) bool { return other == id })
		if on {
			ids = append(ids, id)
		}
		return ids
	})
}
