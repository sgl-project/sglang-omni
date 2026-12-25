package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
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
	if state.Computer {
		setup := a.computerSetup
		state.Setup = &setup
	}
	for _, item := range a.tasks.items {
		p := item.permissions
		if !item.sglive && item.snap.State.Busy() && (p.browser != "" || len(p.grants) > 0 || p.mode == settings.TaskAll || p.mode == settings.TaskCritical) {
			state.CanRevoke = true
			break
		}
	}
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

func (a *app) setTaskPermission(mode string) {
	a.revokeTaskPermissions()
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskPermission = settings.TaskMode(mode) })
}

// Changing the preset never broadens a running turn's permissions.
func (a *app) revokeTaskPermissions() {
	for _, item := range a.tasks.items {
		item.permissions = taskPermissions{}
	}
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
func (s taskComputerSetup) nextPane() string {
	if s.Checking || !s.Checked {
		return ""
	}
	if !s.Access {
		return privacyAccessibility
	}
	if !s.Screen {
		return privacyScreenCapture
	}
	return ""
}

func (a *app) showTaskComputerHelper() { a.checkTaskComputer(true) }

// The helper owns these permissions. Only continue a user-started sequence
// after returning from System Settings and verifying the previous grant.
func (a *app) resumeTaskPermissions() {
	pane := a.computerSetup.awaiting
	a.computerSetup.awaiting = ""
	if pane != "" && a.settingsOpen && a.shownPath() == tasksSettingsPath {
		a.probeTaskComputer(true, pane)
	}
}

func (s taskComputerSetup) nextAfter(previous string) string {
	if previous != "" && (previous != privacyAccessibility || !s.Access) {
		return ""
	}
	return s.nextPane()
}

// Passive checks must never bring Finder or System Settings to the front.
func (a *app) checkTaskComputer(interactive bool) { a.probeTaskComputer(interactive, "") }

func (a *app) probeTaskComputer(interactive bool, previous string) {
	if a.computerSetup.Checking || !a.prefs.Features.TaskComputer {
		return
	}
	a.computerSetup.awaiting = ""
	a.computerSetup.serial++
	serial := a.computerSetup.serial
	a.computerSetup.Checking = true
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		bin, err := a.harnessBinary()
		var status harness.ComputerAccess
		if err == nil {
			status, err = harness.ComputerHelper(ctx, bin)
		}
		a.post(func() {
			if !a.computerSetup.Checking || a.computerSetup.serial != serial {
				return
			}
			a.computerSetup = taskComputerSetup{serial: serial, Failed: err != nil, Checked: err == nil, Access: status.Accessibility, Screen: status.ScreenRecording}
			if !interactive || !a.settingsOpen || a.shownPath() != tasksSettingsPath {
				return
			}
			if err != nil {
				a.toast(i18n.T("Could not verify the DeepSeek Harness helper. Check that the desktop app is installed."))
				return
			}
			pane := a.computerSetup.nextAfter(previous)
			if pane == "" && (!status.Accessibility || !status.ScreenRecording) {
				return
			}
			if pane == "" {
				a.toast(i18n.T("The DeepSeek Harness helper has Accessibility and Screen Recording access."))
				return
			}
			if a.win != nil && a.settingsOpen {
				a.computerSetup.awaiting = pane
				mygo.Shell.ShowItemInFolder(status.Path)
				go mygo.Shell.OpenExternal(pane)
			}
		})
	})
}

func (a *app) setTaskRememberMail(on bool) {
	if a.tasksBusy() || a.prefs.Features.TaskRememberMail == on {
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskRememberMail = on })
	a.closeIdleTaskRuns()
}

func (a *app) setTaskComputer(on bool) {
	if a.tasksBusy() || a.prefs.Features.TaskComputer == on {
		return
	}
	a.computerSetup = taskComputerSetup{serial: a.computerSetup.serial + 1}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskComputer = on })
	if on {
		a.checkTaskComputer(false)
	}
	a.closeIdleTaskRuns()
}
