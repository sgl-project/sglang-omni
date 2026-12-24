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

func (a *app) setTasksOn(on bool) {
	if on == a.prefs.Features.TasksOn || (!on && a.tasksBusy()) {
		return
	}
	if on && a.tasks.sglive && !a.prefs.Features.TaskTold {
		a.tasks.askSGLive = true // the settings dialog asks, then answerSGLive
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn = on })
	if on {
		a.openTasks()
	} else {
		if a.router.Path() == tasksPath {
			a.router.Replace("/home")
			a.pageShown("/home")
		}
		a.panel.selected = false
		a.closeIdleTaskRuns()
		a.syncTaskPanel()
	}
	a.overlaySync()
}

// answerSGLive is the answer to the settings dialog's question before tasks
// first go to an SGLive gateway.
func (a *app) answerSGLive(on bool) {
	a.tasks.askSGLive = false
	if on {
		a.fixTask("", taskFixTold)
		a.setTasksOn(true)
	}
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
	state := buildSettingsTasksViewState(i18n.CurrentTranslator(), a.prefs.Features, homeShort(a.tasksDir(), a.homeDir))
	keys := a.prefs.Features.Task.Keys
	if row := a.settingsForm.taskShortcut; row.custom {
		keys = row.text
	}
	state.Recorder = buildKeyRecorderViewState(i18n.CurrentTranslator(), a.helperRecordsKeys(), keys)
	state.Recorder.RawKeys = a.prefs.Features.Task.Keys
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

// setTaskAsk chooses whether tasks ask before they go beyond their
// folder. It is read as a task's process starts.
func (a *app) setTaskAsk(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskAsk = on })
}

func (a *app) taskBackupDir() string { return filepath.Join(a.harnessDir(), "Backups") }

func (a *app) setTaskCapsule(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskCapsule = on })
	a.syncTaskPanel()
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

func (a *app) setTaskKeys(keys string) {
	// Both recording and typing commit here. Drop AutoFocus so the next
	// chord goes to global shortcuts, even after reopening Settings.
	a.settingsForm.taskShortcut = keyRow{}
	a.updateSettings(func(s *settings.Settings) {
		if keys == "" {
			s.Features.Task = settings.Hotkey{}
			return
		}
		s.Features.Task.Keys = keys
	})
}

func (a *app) setTaskTrigger(trigger int) {
	if trigger < 0 || trigger >= len(triggers) || a.prefs.Features.Task.Keys == "" {
		return
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Task.Trigger = triggers[trigger]
	})
}
