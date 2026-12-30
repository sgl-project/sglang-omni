package main

import (
	"os"
	"runtime"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// tasksRunHere reports whether Vocode can run a task on this computer:
// DeepSeek Harness runs on Macs with Apple silicon and on 64-bit Windows,
// and an SGLive gateway named by VOXTNEW_SGLIVE (the experiment) runs them
// anywhere. Elsewhere Vocode is not offered (#6048: it was listed and on,
// and its install ended with "does not run on this Mac"). Tests replace it.
var tasksRunHere = func() bool { return harness.Runs() || os.Getenv(sgliveEnv) != "" }

// ownChromeHere reports whether a task can use the user's own Chrome: its
// extension's native host (internal/chromebridge) runs on Macs and Linux.
var ownChromeHere = runtime.GOOS != "windows"

// computerPermissionsHere reports whether controlling apps needs the
// system's permissions: macOS's Accessibility and Screen Recording.
// Windows asks for none.
var computerPermissionsHere = runtime.GOOS != "windows"

// resolveTasks turns Vocode off in the app's live settings where it cannot
// run, as Overlay.Dark is resolved there, and the user's Chrome where tasks
// cannot reach it: the saved choice stays, so the same settings on a Mac
// keep it.
func resolveTasks(s *settings.Settings) {
	s.Features.TasksOn = s.Features.TasksOn && tasksRunHere()
	if !ownChromeHere && s.Features.TaskAccount == settings.TaskAccountChrome {
		s.Features.TaskAccount = ""
	}
}
