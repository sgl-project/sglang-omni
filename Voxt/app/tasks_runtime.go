package main

import (
	"path/filepath"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

var taskSystemApplications = "/Applications"

func (a *app) tasksShown() {
	a.tasks.checkID++
	id := a.tasks.checkID
	recheckSpace := a.tasks.setup.err == errSetupDisk
	a.async(func() {
		bin, err := a.harnessBinary()
		spaceAvailable := recheckSpace && taskInstallFits(a.homeDir, bin)
		noKey := err == nil && a.taskKey() == ""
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
	return harness.FindRuntime(taskSystemApplications, filepath.Join(a.homeDir, "Applications"))
}
