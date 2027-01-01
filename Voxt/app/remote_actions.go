package main

// User intents exposed by the Language models page and its dialog.
type remoteCardsActions interface {
	openRemoteProvider(kind, id string)
	testRemoteProvider(kind, id string)
	setRemoteSpeechStreaming(id string, on bool)
	openModelAssignment(kind, id string)
	addCustomProvider()
}

type fallbackActions interface {
	moveLLM(id string, by int)
	setLLMAsked(id string, on bool)
}

type remoteDialogActions interface {
	testDialog()
	saveProviderDialog()
	removeProvider()
	openRemoteKeyURL()
	openChatGPTUsage()
	signInChatGPT()
	cancelChatGPTLogin()
	signOutChatGPT()
	dismissChatGPTError()
}

type remotePageActions interface {
	remoteCardsActions
	fallbackActions
	openOnboarding()
	dismissOnboardingBack()
}

type remoteActions interface {
	remotePageActions
	remoteDialogActions
}

type llmDebugActions interface {
	openRemoteLanguageModels()
	runRemoteDebug()
	useRemoteDebugPrompt()
	dismissLLMDebugResult()
}

// remoteLocalUI points at the independent widgets' state; the dialog's
// controller owns the surrounding saved setup and async operations.
type remoteLocalUI struct {
	dialog *providerDialogLocalUI
}
