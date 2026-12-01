package main

// Composition between app state and the remote area's pure view-state
// builders and views. Shared Speech models callers keep these app facades.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"slices"
)

func (a *app) remoteCardsStateInput(kind local.Kind) remoteCardsStateInput {
	input := remoteCardsStateInput{Kind: kind}
	for _, sv := range services(kind, a.prefs) {
		setup, configured := a.setupOf(kind, sv.id)
		account := providers.Account(kind, sv.id)
		mask, read := a.keyMasks[account]
		test, hasTest := a.provTests[account]
		serviceInput := remoteServiceStateInput{
			Service: sv, Setup: setup, Configured: configured, Missing: a.setupMissing(kind, setup),
			Mask: mask, KeyRead: read, KeySpaced: a.keySpaced[account], Test: test, HasTest: hasTest,
		}
		if configured {
			serviceInput.Used = a.usedBy(kind, sv.id)
		}
		input.Services = append(input.Services, serviceInput)
	}
	return input
}

func (a *app) prepareRemoteDialog() {
	if !a.provDlg.open {
		a.cancelChatGPTLogin()
		return
	}
	setup := a.provDlg.setup()
	a.provDlg.gen.fit(providers.Capabilities(a.provDlg.id, setup.Model))
}

func (a *app) remoteDialogStateInput() *remoteDialogStateInput {
	d := &a.provDlg
	if !d.open {
		return nil
	}
	setup := d.setup()
	account := providers.Account(d.kind, d.id)
	return &remoteDialogStateInput{
		Dialog: d, Service: lookupService(d.kind, d.id), Model: setupModel(d.kind, setup),
		Capabilities: providers.Capabilities(d.id, setup.Model), Mask: a.keyMasks[account],
		KeySpaced: a.keySpaced[account], ChatEmail: a.keyMasks[chatgptAccount()], ChatLogin: a.chatLogin, Unsaved: d.unsaved(),
	}
}

func (a *app) remoteDialogModel() *remoteDialogViewState {
	a.prepareRemoteDialog()
	input := a.remoteDialogStateInput()
	if input == nil {
		return nil
	}
	state := buildRemoteDialogViewState(i18n.CurrentTranslator(), *input)
	return &state
}

func remoteKind(kind string) local.Kind {
	if kind == string(local.ASR) {
		return local.ASR
	}
	return local.LLM
}

func (a *app) openRemoteProvider(kind, id string) { a.openProviderDialog(remoteKind(kind), id) }

func (a *app) testRemoteProvider(kind, id string) {
	modelKind := remoteKind(kind)
	setup, _ := a.setupOf(modelKind, id)
	account := providers.Account(modelKind, id)
	keys := a.keys
	a.testProvider(modelKind, setup, func() (string, error) { return keys.Get(account) })
}

func (a *app) chooseLLMWait(value string) {
	a.llmWaitFor = value + "\x00" + i18n.Locale()
	a.updateSettings(func(s *settings.Settings) { s.Models.LLMWait = value })
}

func (a *app) setLLMSwitch(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Models.LLMSwitch = on })
}

// moveLLM moves language model id by places (-1 up, 1 down) in the order
// Switch models when one fails tries them, and keeps the whole order.
func (a *app) moveLLM(id string, by int) {
	a.updateSettings(func(s *settings.Settings) {
		s.Models.LLMOrder = movedOrder(a.installed(local.LLM), s.Models.LLMOrder, id, by)
	})
}

// movedOrder is the ids of models in order's order, with id moved by
// places (an arrow: 1, a drag: any); unchanged when it cannot move.
func movedOrder(models []local.Model, order []string, id string, by int) []string {
	ids := make([]string, 0, len(models))
	for _, m := range orderedModels(models, order) {
		ids = append(ids, m.ID)
	}
	i := slices.Index(ids, id)
	if i < 0 || i+by < 0 || i+by >= len(ids) {
		return order
	}
	return slices.Insert(slices.Delete(ids, i, i+1), i+by, id)
}

// addCustomProvider opens the dialog of another custom server, saved
// beside the first with its own address, model and key.
func (a *app) addCustomProvider() { a.openProviderDialog(local.LLM, providers.NextCustom(a.prefs)) }

func (a *app) openLLMDebug() { a.navigate(llmDebugPath) }

func (a *app) openRemoteKeyURL() {
	if url := lookupService(a.provDlg.kind, a.provDlg.id).keyURL; url != "" {
		openExternal(url)
	}
}

func (a *app) openChatGPTUsage() { openExternal(chatgptUsageURL) }

func (a *app) dismissChatGPTError() {
	a.chatLogin.err, a.chatLogin.more, a.chatLogin.code = "", "", ""
}
