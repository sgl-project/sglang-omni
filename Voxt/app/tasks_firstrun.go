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
	case taskFixSetup, taskFixUpdate:
		a.setUpHarness(action == taskFixUpdate)
	case taskFixCancelSetup:
		if a.tasks.setup.cancel != nil {
			a.tasks.setup.cancel()
		}
	case taskFixKey:
		a.panelOpenMain()
		a.navigate(remotePath)
		a.openProviderDialog(local.LLM, taskKeyProvider)
		a.provDlg.onKeySaved = func() {
			a.tasks.checkID++
			a.tasks.noKey = false
			a.tasksUI.focusDraft = true
			a.navigate(tasksPath)
		}
	case taskFixTold:
		a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = true })
	case taskFixFolder:
		a.tasks.problem = nil
		a.chooseTasksFolder()
	case taskFixStorage:
		openExternal(storageSettingsURL)
	case taskFixTopUp:
		openExternal(deepseekTopUpURL)
	case taskFixContinue:
		a.continueTask(id)
	}
}

// Updates are staged beside the existing app. Voxt's data may be on another disk.
func taskInstallFits(home, bin string) bool {
	dir := filepath.Join(home, "Applications")
	if bin != "" {
		dir = filepath.Dir(bin)
	}
	free := diskFree(dir)
	return free < 0 || free >= harness.InstallSpace
}

// setUpHarness installs the desktop app or updates it with explicit consent.
func (a *app) setUpHarness(update bool) {
	setup := &a.tasks.setup
	if !a.prefs.Features.TasksOn || setup.busy {
		return
	}
	dir := filepath.Join(a.homeDir, "Applications")
	ctx, cancel := context.WithCancel(context.Background())
	*setup = taskSetup{busy: true, cancel: cancel}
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
		if (!update && lookupErr == harness.ErrNotInstalled) || (update && lookupErr == harness.ErrDesktopOld) {
			if taskInstallFits(a.homeDir, bin) {
				err = installHarness(ctx, dir, bin, progress)
			} else {
				err = errSetupDisk
			}
		}
		if ctx.Err() != nil {
			err = nil // the user stopped it: that says nothing
		}
		cancel()
		a.post(func() {
			a.tasks.setup = taskSetup{err: err, lookupErr: lookupErr}
			a.tasksShown()
		})
	}()
}

// taskSendProblem is what stops a task from starting in dir, in words,
// with the fix; nil when it can.
func taskSendProblem(dir, own, home string) *taskFixViewState {
	if st, err := os.Stat(dir); dir != own && (err != nil || !st.IsDir()) {
		return &taskFixViewState{Text: i18n.T("The folder %s is not there any more.", homeShort(dir, home)), Button: i18n.T("Choose a folder…"), Action: taskFixFolder, Warn: true, Progress: -1}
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

// tasksLeft records that the user left the Tasks page: the tasks that
// end from now on show whole when they come back.
func (a *app) tasksLeft() {
	a.tasksUI.seen, a.tasksUI.opened = a.now(), nil
}

// openTaskRow shows an ended task whole, or as its row again.
func (a *app) openTaskRow(id string, open bool) {
	if a.tasksUI.opened == nil {
		a.tasksUI.opened = map[string]bool{}
	}
	a.tasksUI.opened[id] = open
}

// chooseTaskExample puts an example in the draft, to send or change: the
// words the user most likely changes are selected, so typing replaces them.
func (a *app) chooseTaskExample(text string) {
	a.tasksUI.draft = text
	a.tasksUI.focusDraft = true
	start, end := taskExampleSelection(i18n.CurrentTranslator(), text)
	a.tasksUI.draftSel = &[2]int{start, end}
}
