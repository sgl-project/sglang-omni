package main

// What keeps a draft from going, and what went wrong with a task, each in
// one sentence with the one button that solves it; and the examples of a
// page without tasks.

import (
	"errors"
	"io/fs"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// What a fix's button does (tasksActions.fixTask).
const (
	taskFixSetup       = "setup"
	taskFixUpdate      = "update"
	taskFixCompatible  = "compatible"
	taskFixCancelSetup = "cancel-setup" // stop the download
	taskFixModel       = "model"
	taskFixBrowser     = "browser"
	taskFixService     = "service"
	taskFixKey         = "key"      // Models → DeepSeek
	taskFixTold        = "told"     // Got it
	taskFixFolder      = "folder"   // choose the tasks' folder
	taskFixStorage     = "storage"  // the Mac's Storage settings
	taskFixTopUp       = "top-up"   // the DeepSeek platform's top-up page
	taskFixContinue    = "continue" // go on with a task that broke off
)

// taskFixViewState is a problem, or a step the user still has to take, in
// one sentence, with the button that solves it ("" Action: none).
type taskFixViewState struct {
	Model   string                      `json:"model,omitempty"`
	Address string                      `json:"address,omitempty"`
	Models  []settingsLanguageViewState `json:"models,omitempty"`
	Text    string                      `json:"text"`
	Button  string                      `json:"button"`
	Action  string                      `json:"action"`
	// Warn: something went wrong; else a step of the first use.
	Warn bool `json:"warn"`
	// Detail is what went wrong in the program's words, behind an ⓘ.
	Detail string `json:"detail"`
	// Progress is how far a download is, 0 to 1, while it runs; -1 else.
	Progress float32 `json:"progress"`
}

// errSetupDisk: no room to set DeepSeek Harness up.
var errSetupDisk = errors.New("the disk is too full")

// taskExample is a task a newcomer can send as it is, and the words of it
// the user most likely changes ("" none).
type taskExample struct{ Text, Change string }

// taskExampleList are the examples: none needs a file of the user's, a
// permission, or a tool the Mac may not have.
func taskExampleList(translator *i18n.Translator) []taskExample {
	return []taskExample{
		{translator.T("Look up this week's weather in Beijing"), translator.T("Beijing")},
		{i18n.PlatformFor(translator, "How much free disk space does this Mac have?", "How much free disk space does this PC have?"), ""},
		{translator.T("Write a packing list for a three-day trip and save it as a file"), translator.T("three-day trip")},
		{i18n.PlatformFor(translator, "Which five apps in my Applications folder take the most space?", "Which five apps in my Program Files folder take the most space?"), ""},
	}
}

// taskExampleSelection is what of example text is selected once it is in
// the draft, in runes: the words to change, else the caret at the end.
func taskExampleSelection(translator *i18n.Translator, text string) (int, int) {
	n := len([]rune(text))
	for _, e := range taskExampleList(translator) {
		if e.Text != text || e.Change == "" {
			continue
		}
		if i := strings.Index(text, e.Change); i >= 0 {
			start := len([]rune(text[:i]))
			return start, start + len([]rune(e.Change))
		}
	}
	return n, n
}

func taskModelHint(translator *i18n.Translator) string {
	return translator.T("The model must support streaming and tool calls.")
}

// taskBlocks are what keeps a draft from being sent, in the order to do
// them; none when it can go. The floating draft shows the same lines.
func taskBlocks(translator *i18n.Translator, input tasksViewStateInput) []taskFixViewState {
	if input.Missing || input.Setup.busy {
		return []taskFixViewState{taskSetupBlock(translator, input.Setup)}
	}
	if input.ModelProblem != nil {
		return []taskFixViewState{*input.ModelProblem}
	}
	var blocks []taskFixViewState
	if input.NoKey && input.Model != "" {
		blocks = append(blocks, taskFixViewState{Text: translator.T("Check the API key for %s.", input.Model+" ("+input.Address+")"), Button: translator.T("Language models"), Action: taskFixService, Progress: -1})
	} else if input.NoKey && len(input.Models) > 0 {
		blocks = append(blocks, taskFixViewState{Text: taskModelHint(translator), Button: translator.T("Choose task model"), Action: taskFixModel, Models: input.Models, Progress: -1})
	} else if input.NoKey {
		blocks = append(blocks, taskFixViewState{Text: translator.T("This task uses DeepSeek."), Button: translator.T("Add the key"), Action: taskFixKey, Progress: -1})
	}
	if !input.NoKey && !input.Told && input.SGLive {
		blocks = append(blocks, taskFixViewState{Model: "SGLive", Text: sgliveNotice(translator), Button: translator.T("Got it"), Action: taskFixTold, Progress: -1})
	} else if !input.NoKey && !input.Told {
		destination := input.Model
		if destination == "" {
			destination = "DeepSeek"
		}
		notice := translator.T("Vocode can read files and use the web. What they read goes to this model.\nVocode can change files in task and temporary folders and may write documents in your home folder without asking. Review Vocode permissions in Settings.")
		if input.Ask {
			notice = translator.T("Vocode can read files and use the web. What they read goes to this model.\nVocode can edit or delete files in the task and temporary folders without asking. Other changes need your approval.")
		}
		blocks = append(blocks, taskFixViewState{Model: destination, Address: input.Address, Text: notice,
			Button: translator.T("Got it"), Action: taskFixTold, Progress: -1})
	}
	return blocks
}

// sgliveNotice says what an SGLive gateway sends and does, before anything
// is sent to it: in the composer, and in Settings when tasks are turned on.
func sgliveNotice(translator *i18n.Translator) string {
	return translator.T("During a task, SGLive can take pictures of your whole screen. Its gateway sends them, your request and the names of buttons and windows to the model set in the gateway. The gateway's settings choose the model, and Voxt cannot show which one. If the model runs elsewhere, this data leaves your Mac.\nClose anything you do not want to share. SGLive can also click and type in your apps.")
}

func taskDesktopProblem(translator *i18n.Translator, err error) *taskFixViewState {
	var text string
	switch err {
	case harness.ErrDesktopOld:
		return &taskFixViewState{Text: translator.T("Update DeepSeek Harness to %s to use tasks.", harness.DesktopVersion), Button: translator.T("Update Harness"), Action: taskFixUpdate, Warn: true, Progress: -1}
	case harness.ErrDesktopUnknown:
		if !taskPrivateCopies {
			return &taskFixViewState{Text: translator.T("Voxt does not know this version of DeepSeek Harness. Install DeepSeek Harness %s from DeepSeek.", harness.DesktopVersion), Warn: true, Progress: -1}
		}
		return &taskFixViewState{Text: translator.T("Keep your version of DeepSeek Harness and install %s for Voxt only (%d MB).", harness.DesktopVersion, (harness.DownloadSize+500_000)/1_000_000), Button: translator.T("Install for Voxt"), Action: taskFixCompatible, Warn: true, Progress: -1}
	case harness.ErrDesktopInvalid:
		text = translator.T("Voxt could not verify DeepSeek Harness. Reinstall it from DeepSeek.")
	default:
		return nil
	}
	return &taskFixViewState{Text: text, Warn: true, Progress: -1}
}

// taskSetupBlock is the line of a missing DeepSeek Harness: an offer to set
// it up, how far that is, or why it did not work.
func taskSetupBlock(translator *i18n.Translator, setup taskSetup) taskFixViewState {
	if !setup.busy && setup.err == nil {
		if problem := taskDesktopProblem(translator, setup.lookupErr); problem != nil {
			return *problem
		}
	}
	retry := translator.T("Try again")
	action := taskFixSetup
	if setup.lookupErr == harness.ErrDesktopOld {
		action = taskFixUpdate
	} else if setup.lookupErr == harness.ErrDesktopUnknown {
		action = taskFixCompatible
	}
	switch {
	case setup.busy:
		block := taskFixViewState{Text: translator.T("Setting up DeepSeek Harness…"), Button: translator.T("Cancel"), Action: taskFixCancelSetup}
		if setup.total > 0 {
			block.Text = translator.T("Setting up DeepSeek Harness… %d of %d MB", (setup.done+500_000)/1_000_000, (setup.total+500_000)/1_000_000)
			block.Progress = float32(setup.done) / float32(setup.total)
		}
		return block
	case errors.Is(setup.err, harness.ErrDownload):
		return taskFixViewState{Text: translator.T("Could not download DeepSeek Harness. Check the network."), Button: retry, Action: action, Warn: true, Detail: setup.err.Error(), Progress: -1}
	case errors.Is(setup.err, harness.ErrDamaged):
		return taskFixViewState{Text: translator.T("The download of DeepSeek Harness was damaged."), Button: retry, Action: action, Warn: true, Detail: setup.err.Error(), Progress: -1}
	case action == taskFixUpdate && errors.Is(setup.err, fs.ErrPermission):
		return taskFixViewState{Text: translator.T("Voxt cannot update this installation. Open DeepSeek Harness and check for updates."), Warn: true, Progress: -1}
	case setup.err == harness.ErrInUse:
		return taskFixViewState{Text: translator.T("Quit DeepSeek Harness before updating."), Button: retry, Action: action, Warn: true, Progress: -1}
	case setup.err == errSetupDisk:
		return taskFixViewState{Text: translator.T("DeepSeek Harness needs about %d MB of free disk.", harness.InstallSpace>>20), Button: translator.T("Free up space"), Action: taskFixStorage, Warn: true, Progress: -1}
	case errors.Is(setup.err, harness.ErrUnsupported):
		return taskFixViewState{Text: i18n.PlatformFor(translator, "DeepSeek Harness does not run on this Mac.", "DeepSeek Harness does not run on this PC."), Warn: true, Progress: -1}
	case setup.err != nil:
		return taskFixViewState{Text: translator.T("Could not set up DeepSeek Harness."), Button: retry, Action: action, Warn: true, Detail: setup.err.Error(), Progress: -1}
	}
	return taskFixViewState{Text: translator.T("Install the DeepSeek Harness app for tasks (%d MB).", (harness.DownloadSize+500_000)/1_000_000),
		Button: translator.T("Install"), Action: taskFixSetup, Progress: -1}
}
