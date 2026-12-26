package main

import (
	"context"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type histSettingsState struct {
	pruneTo      settings.History
	usageN       int
	usageBytes   int64
	usageFor     string
	usageSeq     int
	audioMissing string
	busy         string
	done, total  int
	cancel       context.CancelFunc
	pruning      bool
	pruneAgain   bool
	textBusy     bool
}

func (a *app) histSearch() string { return strings.TrimSpace(a.histUI.query) }

func (a *app) openHistorySettingsDialog() {
	a.histSetUI.open, a.histSet.usageFor = true, ""
	if a.histSet.busy == "" {
		a.applyAudioDir()
	}
}

func (a *app) prepareHistorySettings() {
	if !a.histSetUI.open {
		return
	}
	if a.histSet.usageFor == "" {
		a.loadRecordingUsage()
	}
}

func (a *app) historySettingsModel() historySettingsViewState {
	return buildHistorySettingsViewState(i18n.CurrentTranslator(), historySettingsStateInput{
		Open: a.histSetUI.open, AudioDir: a.prefs.History.AudioDir, DefaultAudioDir: a.defaultAudioDir,
		HomeDir: a.homeDir, AudioMissing: a.histSet.audioMissing, UsageN: a.histSet.usageN, UsageBytes: a.histSet.usageBytes,
		UsageFor: a.histSet.usageFor, Busy: a.histSet.busy, Done: a.histSet.done, Total: a.histSet.total,
		CanCancel: a.histSet.cancel != nil, Kind: a.histUI.kind(), Query: a.histUI.query,
		ExportSelection: a.histSetUI.exportSel, TextScope: a.histSetUI.textScope, TextFormat: a.histSetUI.textFormat,
		TextBusy: a.histSet.textBusy,
		PruneAsk: a.histSetUI.pruneAsk, PruneN: a.histSetUI.pruneN,
		DeleteAudioAsk: a.histSetUI.delAudioAsk,
	})
}

func (a *app) chooseHistoryRecordingFolder() {
	chooseFolder(a, i18n.T("Move the recordings to…"), i18n.T("Move here"), a.moveRecordings)
}

func (a *app) showHistoryRecordingFolder() {
	revealInFinder(a.lib.store.History().AudioDir())
}

func (a *app) useDefaultHistoryRecordingFolder() { a.moveRecordings("") }

func (a *app) exportHistoryRecordings(shown bool) {
	chooseFolder(a, i18n.T("Export the recordings to…"), i18n.T("Export here"), func(directory string) {
		a.exportRecordings(directory, shown)
	})
}

// setHistoryKeep keeps the history for days, 0 for good.
func (a *app) setHistoryKeep(days int) {
	next := a.prefs.History
	if next.CleanupOff = days == 0; next.CleanupOff {
		a.saveCleanup(next)
		return
	}
	next.KeepDays = days
	a.askCleanup(next)
}

func (a *app) savePendingHistoryCleanup() { a.saveCleanup(a.histSet.pruneTo) }

func (a *app) deleteHistoryRecordings() { a.deleteRecordings() }

func (a *app) cancelHistoryWork() {
	if a.histSet.cancel != nil {
		a.histSet.cancel()
	}
}

func (a *app) showHistorySettings() {
	a.navigate("/history")
	a.openHistorySettingsDialog()
}
