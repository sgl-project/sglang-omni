package main

type featureDemoState struct {
	local featureUI
}

func (host *meetingDemoHost) selectFeatureFixture(state *featureViewState) {
	host.feature = featureDemoState{}
	if state == nil {
		return
	}
	host.feature.local = featureUI{
		asr: state.Models.ASR.Value, llm: state.Models.LLM.Value,
	}
	if state.Prompt.Target != nil {
		host.feature.local.lang = state.Prompt.Target.Value
	}
	if state.Shortcuts.EndWord != nil {
		host.feature.local.endWord = endWordEdit{sel: state.Shortcuts.EndWord.Value, custom: state.Shortcuts.EndWord.Custom, text: state.Shortcuts.EndWord.CustomText}
	}
}

func (host *meetingDemoHost) openFeaturePermissions()  { host.record("openFeaturePermissions") }
func (host *meetingDemoHost) openFeatureSpeechModels() { host.record("openFeatureSpeechModels") }
func (host *meetingDemoHost) openFeatureLanguageModels() {
	host.record("openFeatureLanguageModels")
}
func (host *meetingDemoHost) selectFeatureModel(feature, kind, id string) {
	host.record("selectFeatureModel %s %s %q", feature, kind, id)
}

func (host *meetingDemoHost) setFeatureEnhance(on bool) { host.record("setFeatureEnhance %t", on) }
func (host *meetingDemoHost) setFeatureCleanup(on bool) { host.record("setFeatureCleanup %t", on) }
func (host *meetingDemoHost) setFeatureStructure(on bool) {
	host.record("setFeatureStructure %t", on)
}
func (host *meetingDemoHost) setFeatureCard(feature string, on bool) {
	host.record("setFeatureCard %s %t", feature, on)
}
func (host *meetingDemoHost) setFeatureCleanWhen(when string) {
	host.record("setFeatureCleanWhen %q", when)
}
func (host *meetingDemoHost) selectFeatureTarget(code string) {
	host.record("selectFeatureTarget %q", code)
}
func (host *meetingDemoHost) addFeatureTargetVariable() { host.record("addFeatureTargetVariable") }
func (host *meetingDemoHost) setFeatureEndWord(word string) {
	host.record("setFeatureEndWord %q", word)
}
func (host *meetingDemoHost) setFeatureEndWordAutoKeyOnly(on bool) {
	host.record("setFeatureEndWordAutoKeyOnly %t", on)
}

// transcriptResult (onboardingActions, historyActions): the demo has no WebView, so results draw as plain text.
func (host *meetingDemoHost) transcriptResult(*uiContext, string, string, bool, bool) bool {
	return false
}

func (host *meetingDemoHost) revertLabChange(id string)   { host.record("revertLabChange %s", id) }
func (host *meetingDemoHost) runLabTest(feature string)   { host.record("runLabTest %s", feature) }
func (host *meetingDemoHost) saveLabText(id, text string) { host.record("saveLabText %s %q", id, text) }
func (host *meetingDemoHost) restoreLabText(id string)    { host.record("restoreLabText %s", id) }
