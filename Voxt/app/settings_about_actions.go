package main

type settingsAboutActions interface {
	// openReport checks Voxt and shows what a report would send; reportBug
	// opens the issue with it.
	openReport()
	closeReport()
	reportBug(services aboutServices)
}
