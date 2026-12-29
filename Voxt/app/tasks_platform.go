package main

import (
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The signed desktop SDK supports Apple silicon and Windows x64. A
// separately configured SGLive task gateway can also run on other hosts.
var tasksRunHere = func() bool { return harness.Runs() || os.Getenv(sgliveEnv) != "" }

// resolveTasks turns Vocode off in the app's live settings where it cannot
// run, as Overlay.Dark is resolved there: the saved choice stays, so the
// same settings on a Mac keep it.
func resolveTasks(s *settings.Settings) {
	s.Features.TasksOn = s.Features.TasksOn && tasksRunHere()
}
