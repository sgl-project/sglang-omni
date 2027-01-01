package main

import (
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// tasksRunHere reports whether Vocode can run a task on this computer:
// DeepSeek Harness runs only on Macs with Apple silicon, and an SGLive
// gateway named by VOXTNEW_SGLIVE (the experiment) runs them anywhere.
// Elsewhere, Windows included, Vocode is not offered (#6048: it was listed
// and on, and its install ended with "does not run on this Mac"). Tests
// replace it.
var tasksRunHere = func() bool { return harness.Runs() || os.Getenv(sgliveEnv) != "" }

// resolveTasks turns Vocode off in the app's live settings where it cannot
// run, as Overlay.Dark is resolved there: the saved choice stays, so the
// same settings on a Mac keep it.
func resolveTasks(s *settings.Settings) {
	s.Features.TasksOn = s.Features.TasksOn && tasksRunHere()
}
