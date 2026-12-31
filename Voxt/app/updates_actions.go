package main

type updatesActions interface {
	copyHistoryText(text string)
	showProjectActivity(on bool)
	refreshProjectActivity()
	checkForUpdates()
	setAutoCheck(on bool)
	setAutoInstall(on bool)
	setBeta(on bool)
	relaunch()
}

type releaseActions interface {
	checkReleasesNow()
	downloadRelease(address string)
}
