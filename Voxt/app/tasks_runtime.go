package main

import (
	"path/filepath"
	"runtime"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// taskSystemApplications is where an app for all users is (DeepSeek's
// installer puts the app there only when asked to on Windows).
var taskSystemApplications = systemApplications()

// taskUserApplications is the user's own, where the installer puts it for
// them.
func (a *app) taskUserApplications() string { return userApplications(a.homeDir) }

func (a *app) tasksShown() {
	a.tasks.checkID++
	id := a.tasks.checkID
	model := a.prefs.Features.TaskModel
	recheckSpace := a.tasks.setup.err == errSetupDisk
	a.async(func() {
		bin, err := a.harnessBinary()
		spaceAvailable := recheckSpace && taskInstallFits(a.taskInstallDir(err), bin)
		noKey := err == nil && a.taskKey(model) == ""
		a.post(func() {
			if a.tasks.checkID == id {
				a.recordTaskRuntime(err, noKey)
				if spaceAvailable && a.tasks.setup.err == errSetupDisk {
					a.tasks.setup.err = nil
				}
			}
		})
	})
}

// The user can install Harness, add a key or free up space outside Voxt.
const tasksLookAgainEvery = 3 * time.Second

func (a *app) tasksLookAgain(now time.Time) {
	if !a.tasks.noKey && !a.tasks.missing || now.Sub(a.tasks.looked) < tasksLookAgainEvery || a.tasks.setup.busy {
		return
	}
	a.tasks.looked = now
	a.tasksShown()
}

func (a *app) taskHome() string { return filepath.Join(a.harnessDir(), "home") }

func (a *app) recordTaskRuntime(err error, noKey bool) {
	a.tasks.missing, a.tasks.found, a.tasks.noKey = err != nil, err == nil, noKey
	if a.tasks.setup.lookupErr != err {
		a.tasks.setup.err = nil
		a.tasks.setup.lookupErr = err
	}
}

// harnessBinary is the runtime's program; an error without the runtime.
func (a *app) harnessBinary() (string, error) {
	if a.findHarness != nil {
		return a.findHarness()
	}
	bin, err := harness.FindRuntime(taskSystemApplications, a.taskUserApplications())
	if err == nil || err == harness.ErrDesktopInvalid || !taskPrivateCopies {
		return bin, err
	}
	// Use only a complete desktop bundle. Launch still requires its signature.
	private, problem := harness.FindRuntime(a.taskInstallDir(harness.ErrDesktopUnknown))
	if problem == nil || problem == harness.ErrDesktopInvalid {
		return private, problem
	}
	return bin, err
}

// A newer shared app belongs to the user. Never replace it with an older build.
func (a *app) taskInstallDir(problem error) string {
	if problem == harness.ErrDesktopUnknown && taskPrivateCopies {
		return filepath.Join(a.harnessDir(), "desktop", harness.DesktopVersion)
	}
	return a.taskUserApplications()
}

// taskPrivateCopies says whether Voxt can keep a copy of DeepSeek Harness of
// its own beside the user's. On Windows the installer registers the app
// for the user under one id, so a second copy would take the place of
// theirs in Installed apps.
var taskPrivateCopies = runtime.GOOS != "windows"
