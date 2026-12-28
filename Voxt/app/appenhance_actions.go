package main

type appEnhancementActions interface {
	// addAppEnhancementGroup opens a new rule's sheet, and
	// saveAppEnhancementGroup keeps what the sheet has.
	addAppEnhancementGroup()
	saveAppEnhancementGroup()
	duplicateAppEnhancementGroup(id string)
	deleteAppEnhancementGroup(id string)
	openAppEnhancementApps()
	openAppEnhancementBrowsers()
	setAppEnhancementGroupName(id, name string)
	setAppEnhancementGroupEnabled(id string, on bool)
	setAppEnhancementGroupFeature(id, feature string, on bool)
	setAppEnhancementGroupTranscribeCleanup(id, value string)
	setAppEnhancementGroupPrompt(id, prompt string)
	toggleAppEnhancementApp(bundleID string)
	removeAppEnhancementApp(id, bundleID string)
	addAppEnhancementBundle(id, bundleID string)
	addAppEnhancementURL(id, pattern string)
	removeAppEnhancementURL(id string, index int)
	setAppEnhancementAutoKey(id, keys string)
	commitAppEnhancementCustomAutoKey(id, keys string)
	addAppEnhancementBrowser(bundleID, name string)
	removeAppEnhancementBrowser(bundleID string)
}
