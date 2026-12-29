package main

import (
	"errors"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Keep the first-run examples within the operations available from the
// document SDK. Selecting one only fills the draft.
func documentExamples(translator *i18n.Translator) []taskExample {
	return []taskExample{
		{translator.T("Draft an itinerary for three days in Beijing and save it as a text file"), translator.T("Beijing")},
		{translator.T("Create a meeting agenda template and save it as agenda.md"), ""},
		{translator.T("Write a packing list for a three-day trip and save it as a file"), translator.T("three-day trip")},
		{translator.T("Make a weekly checklist and save it as a CSV file"), ""},
	}
}

func documentTaskNotice(translator *i18n.Translator) string {
	return translator.T("Vocode reads and changes documents in the task folder without asking. Your requests, selections and the files it reads go to the selected model.\nPut only files you want to share in that folder. This Windows version cannot run commands or control apps.")
}

func documentSetupBlock(translator *i18n.Translator, setup taskSetup) taskFixViewState {
	switch {
	case setup.busy:
		return taskSetupBlock(translator, setup)
	case errors.Is(setup.err, errSetupDisk):
		return taskFixViewState{Text: translator.T("DeepSeek Harness needs about %d MB of free disk.", harness.WindowsInstallSpace>>20), Button: translator.T("Free up space"), Action: taskFixStorage, Warn: true, Progress: -1}
	case errors.Is(setup.lookupErr, harness.ErrDesktopInvalid), errors.Is(setup.err, harness.ErrDesktopInvalid):
		return taskFixViewState{Text: translator.T("Voxt could not verify its private DeepSeek Harness. Check the task runtime folder."), Warn: true, Progress: -1}
	case setup.err != nil:
		return taskSetupBlock(translator, setup)
	default:
		return taskFixViewState{Text: translator.T("Install DeepSeek Harness %s for Voxt only (%d MB) to work with documents on Windows.", harness.WindowsVersion, (harness.WindowsDownloadSize+500000)/1000000), Button: translator.T("Install"), Action: taskFixSetup, Progress: -1}
	}
}
