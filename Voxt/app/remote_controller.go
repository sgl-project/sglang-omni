package main

// Composition between app state and the remote area's pure view-state
// builders and views. Shared Speech models callers keep these app facades.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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
	if a.provDlg.kind == local.LLM {
		setup := a.provDlg.setup()
		a.provDlg.gen.fit(providers.Capabilities(a.provDlg.id, setupModel(a.provDlg.kind, setup)))
	}
}

func (a *app) remoteDialogStateInput() *remoteDialogStateInput {
	d := &a.provDlg
	if !d.open {
		return nil
	}
	setup := d.setup()
	model := setupModel(d.kind, setup)
	account := providers.Account(d.kind, d.id)
	return &remoteDialogStateInput{
		Dialog: d, Service: lookupService(d.kind, d.id), Model: model,
		Streaming:    d.kind == local.ASR && providers.SpeechStreaming(setup),
		Capabilities: providers.Capabilities(d.id, model), Mask: a.keyMasks[account],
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

func (a *app) setRemoteSpeechStreaming(id string, on bool) {
	setup, _ := providers.SpeechSetup(a.prefs, id)
	stream, file := providers.SpeechRoutes(setup)
	if on && !stream || !on && !file {
		return
	}
	setup.Stream = &on
	a.updateSettings(func(s *settings.Settings) { providers.PutSpeech(s, setup) })
	a.syncRemote()
}

// addCustomProvider opens the dialog of another custom server, saved
// beside the first with its own address, model and key.
func (a *app) addCustomProvider() { a.openProviderDialog(local.LLM, providers.NextCustom(a.prefs)) }

func (a *app) openRemoteKeyURL() {
	if url := lookupService(a.provDlg.kind, a.provDlg.id).keyURL; url != "" {
		openExternal(url)
	}
}

func (a *app) openChatGPTUsage() { openExternal(chatgptUsageURL) }

func (a *app) dismissChatGPTError() {
	a.chatLogin.err, a.chatLogin.more, a.chatLogin.code = "", "", ""
}
