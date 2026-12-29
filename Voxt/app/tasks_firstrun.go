package main

// The first use of tasks, and what solves each thing that stands in the
// way (tasks_first_state.go has the words): DeepSeek Harness set up from
// the page, the key, Got it, a folder that went away, a full disk.

import (
	"context"
	"os"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Keep discovery separate from download failures across page refreshes.
type taskSetup struct {
	busy        bool
	done, total int64
	lookupErr   error
	err         error // last download failure
	cancel      context.CancelFunc
	finished    <-chan struct{}
}

// installHarness sets up the runtime in dir (tests replace it).
var installHarness = harness.Install

// deepseekTopUpURL is where a DeepSeek account gets balance, and
// storageSettingsURL opens Storage in System Settings.
const (
	deepseekTopUpURL   = "https://platform.deepseek.com/top_up"
	storageSettingsURL = "x-apple.systempreferences:com.apple.settings.Storage"
)

// taskDiskLow is the least free disk a task starts with: it writes its
// session, and the user's files.
const taskDiskLow = 100 << 20

// fixTask does what the button of a problem's line says; id is the task
// the problem is of, "" for the page's.
func (a *app) fixTask(id, action string) {
	switch action {
	case taskFixSetup, taskFixUpdate, taskFixCompatible:
		a.setUpHarness(action)
	case taskFixCancelSetup:
		if a.tasks.setup.cancel != nil {
			a.tasks.setup.cancel()
		}
	case taskFixModel, taskFixBrowser:
		a.panelOpenMain()
		a.navigate(tasksSettingsPath)
	case taskFixService:
		a.panelOpenMain()
		a.navigate(remotePath)
	case taskFixKey:
		a.panelOpenMain()
		a.openProviderDialog(local.LLM, taskKeyProvider)
		a.provDlg.taskKeyOnly = true
	case taskFixTold:
		a.updateSettings(func(s *settings.Settings) {
			s.Features.TaskTold, s.Features.TaskToldSGLive, s.Features.TaskToldDocuments = true, a.tasks.sglive, a.documentTasks
		})
	case taskFixFolder:
		a.tasks.problem = nil
		a.chooseTasksFolder()
	case taskFixStorage:
		openExternal(systemSettingsURL(storageSettingsURL))
	case taskFixTopUp:
		openExternal(deepseekTopUpURL)
	case taskFixContinue:
		a.continueTask(id)
	}
}

// Updates are staged beside the existing app. Voxt's data may be on another disk.
func taskInstallFits(dir, bin string) bool {
	if bin != "" {
		dir = filepath.Dir(bin)
	}
	free := diskFree(dir)
	return free < 0 || free >= harness.InstallSpace
}

func (a *app) taskRuntimeFits(dir, bin string) bool {
	if a.documentTasks {
		free := diskFree(a.dataDir())
		return free < 0 || free >= harness.WindowsInstallSpace
	}
	return taskInstallFits(dir, bin)
}

// setUpHarness installs the desktop app or updates it with explicit consent.
func (a *app) setUpHarness(action string) {
	setup := &a.tasks.setup
	if a.quitting || !a.prefs.Features.TasksOn || setup.busy {
		return
	}
	expected := map[string]error{
		taskFixSetup:      harness.ErrNotInstalled,
		taskFixUpdate:     harness.ErrDesktopOld,
		taskFixCompatible: harness.ErrDesktopUnknown,
	}[action]
	if expected == nil {
		return
	}
	dir := a.taskInstallDir(expected)
	ctx, cancel := context.WithCancel(context.Background())
	finished := make(chan struct{})
	*setup = taskSetup{busy: true, cancel: cancel, finished: finished}
	shown := int64(-1)
	progress := func(done, total int64) {
		if done>>20 == shown && done != total {
			return // a word a megabyte, not one a packet
		}
		shown = done >> 20
		a.post(func() {
			if a.tasks.setup.busy {
				a.tasks.setup.done, a.tasks.setup.total = done, total
			}
		})
	}
	go func() {
		// An old task card may still offer to install after the user installed the app.
		bin, lookupErr := a.harnessBinary()
		var err error
		if lookupErr == expected && ctx.Err() == nil {
			if !a.documentTasks {
				harness.CleanInstallStaging(ctx, dir, bin)
			}
			if !a.taskRuntimeFits(dir, bin) {
				err = errSetupDisk
			} else if ctx.Err() == nil {
				err = installHarness(ctx, dir, bin, progress)
			}
		}
		if ctx.Err() != nil {
			err = nil // the user stopped it: that says nothing
		}
		cancel()
		close(finished) // staging has been removed, even if the window has closed
		a.post(func() {
			a.tasks.setup = taskSetup{err: err, lookupErr: lookupErr}
			if !a.quitting {
				a.tasksShown()
			}
		})
	}()
}

// taskSendProblem is what stops a task from starting in dir, in words,
// with the fix; nil when it can.
func taskSendProblem(dir, own, home string) *taskFixViewState {
	if st, err := os.Stat(dir); dir != own && (err != nil || !st.IsDir()) {
		return &taskFixViewState{Text: i18n.T("The folder %s is not there any more.", homeShort(dir, home)), Button: i18n.T("Choose a folder…"), Action: taskFixFolder, Warn: true, Progress: -1}
	}
	if !taskFolderAllowed(dir, home) || !taskFolderAllowed(taskRealPath(dir), taskRealPath(home)) {
		return &taskFixViewState{Text: i18n.T("That folder holds your whole home folder. Choose another one."), Button: i18n.T("Choose a folder…"), Action: taskFixFolder, Warn: true, Progress: -1}
	}
	probe := dir
	if _, err := os.Stat(probe); err != nil {
		probe = filepath.Dir(dir)
	}
	if free := diskFree(probe); free >= 0 && free < taskDiskLow {
		return &taskFixViewState{Text: i18n.T("The disk is almost full."), Button: i18n.T("Free up space"), Action: taskFixStorage, Warn: true, Progress: -1}
	}
	return nil
}

// Tasks sent on the page stay visible for this visit, even under a filter.
func (a *app) tasksLeft() {
	a.tasksUI.sent = nil
	a.panel.fromList = false
}

// Keep the draft with its task and free the page's new-task editor.
func (a *app) collapseTaskDraft() {
	if a.tasks.to == "" || a.tasks.sending || !a.parkTaskDraft() {
		return
	}
	a.showTaskDraft(waitingTaskDraft{})
	a.tasks.to, a.tasks.problem, a.tasksUI.focusDraft = "", nil, false
}

// chooseTaskExample puts an example in the draft, to send or change: the
// words the user most likely changes are selected, so typing replaces them.
func (a *app) chooseTaskExample(text string) {
	a.tasksUI.draft = text
	a.syncTaskComposing()
	a.tasksUI.focusDraft = true
	start, end := taskExampleSelection(i18n.CurrentTranslator(), text)
	a.tasksUI.draftSel = &[2]int{start, end}
}
