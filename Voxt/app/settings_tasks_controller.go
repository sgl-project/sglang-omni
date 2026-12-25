package main

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Keep the controls visible until the task and its background services stop.
func (a *app) tasksBusy() bool {
	if a.tasks.sending || a.tasks.setup.busy || (a.sess.Task && a.sess.State.Live()) {
		return true
	}
	for _, item := range a.tasks.items {
		if !item.atRest() || item.inserting || item.services != nil {
			return true
		}
	}
	return false
}

// recheckTaskTold forgets what the user agreed to when it was said about the
// other one of DeepSeek Harness and SGLive.
// shortcut: one agreement is kept, so going back asks again; keep two if people switch often.
func (a *app) recheckTaskTold() {
	if f := a.prefs.Features; f.TaskTold && f.TaskToldSGLive != a.tasks.sglive {
		a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = false })
	}
}

func (a *app) closeIdleTaskRuns() {
	if warm := a.tasks.warm; warm != nil {
		a.tasks.warm = nil
		a.async(warm.Close)
	}
	for _, item := range a.tasks.items {
		a.leaveTaskRun(item)
	}
}

func (a *app) tasksSettingsModel() settingsTasksViewState {
	state := buildSettingsTasksViewState(a.prefs.Features, homeShort(a.tasksDir(), a.homeDir))
	state.Busy = a.tasksBusy()
	state.Model = taskModelLabel(a.prefs.Features.TaskModel)
	state.Address = a.prefs.Features.TaskModel.BaseURL
	state.Models = a.taskModelOptions(false)
	return state
}

func (a *app) chooseTasksFolder() {
	chooseFolder(a, i18n.T("Choose the task folder"), i18n.T("Choose"), func(dir string) {
		// Tasks that ask still write in their folder without asking: not all
		// of the home.
		if rel, err := filepath.Rel(dir, a.homeDir); err != nil || rel != ".." && !strings.HasPrefix(rel, "../") {
			a.toast(i18n.T("That folder holds your whole home folder. Choose another one."))
			return
		}
		a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = dir })
	})
}

func (a *app) taskBackupDir() string { return filepath.Join(a.harnessDir(), "Backups") }

func (a *app) setTaskCapsule(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskCapsule = on })
	a.syncTaskPanel()
}

func (a *app) setTaskAsk(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskAsk = on })
}

func (a *app) setTaskBackup(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskBackup = on })
}

func (a *app) showTaskBackups(versions bool) {
	dir := a.taskBackupDir()
	if versions {
		dir = filepath.Join(a.taskHome(), "Versions")
	}
	a.async(func() {
		err := os.MkdirAll(dir, 0700)
		info, statErr := os.Lstat(dir)
		a.post(func() {
			if err != nil || statErr != nil || !info.IsDir() {
				a.toast(i18n.T("Could not open the backup folder."))
				return
			}
			a.openStorageFolder(dir)
		})
	})
}
