package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/harness"

func (a *app) connectTaskRuntime() {
	a.documentTasks = harness.Runs()
	a.findHarness = func() (string, error) {
		return harness.FindWindowsDesktop(a.taskInstallDir(nil))
	}
}
