package main

type historyTextFormat string

const (
	historyTextMarkdown historyTextFormat = "md"
	historyTextJSONL    historyTextFormat = "jsonl"
)

type historyActions interface {
	loadHistory()
	searchHistory(query string)
	showHistoryTab(tab int)
	openHistoryDetail(id string)
	closeHistoryDetail()
	openHistoryFeature(feature string)
	openHistoryPrivacy()
	openHistorySettingsDialog()
	// saveHistoryDetailWidth keeps the detail width in DIPs at 100 %, 0 for the default.
	saveHistoryDetailWidth(width float64)
	copyHistoryText(text string)
	showHistoryRecording(id string)
	retryHistoryEntry(id string)
	deleteHistoryEntry(id string)
	setHistoryFilter(hideFailed, onlyRecordings bool)
	addWordFromHistory()
	// exportHistory saves the shown entries as text, with their recordings beside it.
	exportHistory(format historyTextFormat, recordings bool)
	// transcriptResult shows a result with its Markdown, code and math
	// (#4105, transcript_preview_controller.go) and says whether it did;
	// the view draws the plain text when not.
	transcriptResult(c *uiContext, key, source string, transcript, streaming bool) bool
}

type historySettingsActions interface {
	chooseHistoryRecordingFolder()
	showHistoryRecordingFolder()
	useDefaultHistoryRecordingFolder()
	exportHistoryRecordings(shown bool)
	exportShownHistoryText(shown bool, format historyTextFormat)
	savePendingHistoryCleanup()
	deleteHistoryRecordings()
	cancelHistoryWork()
}

type historyAccessActions interface {
	setHistoryAccess(on bool)
}
