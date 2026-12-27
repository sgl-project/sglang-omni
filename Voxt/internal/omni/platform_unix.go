//go:build !windows && !linux

package omni

import (
	"os/exec"
	"time"
)

// DefaultStartTimeout is Config.StartTimeout's zero value. Voxt's: a cold
// first load compiles Metal kernels.
const DefaultStartTimeout = 180 * time.Second

// WarmOnInstall: no; a model loads at its first use, as before the Windows
// runtime.
const WarmOnInstall = false

// platformEnv is what the servers' environment env gets on this platform:
// nothing.
func platformEnv(env []string, binary string) []string { return nil }

// cudaEnv is nothing: MLX uses Metal.
func cudaEnv(folder string) []string { return nil }

// kindEnv is what the servers of kind get besides: nothing.
func kindEnv(kind string) []string { return nil }

// shortPath is p: the servers take paths in UTF-8.
func shortPath(p string) string { return p }

// libraryFolder is "" for the user's temporary folder: ExecuTorch deletes the
// libraries that it writes there as soon as it has loaded them.
func libraryFolder() string { return "" }

// Runs reports whether this platform's runtime serves model id: every
// model.
func Runs(id string) bool { return true }

// noWindow leaves cmd as it is: a server has no window to hide here.
func noWindow(cmd *exec.Cmd) {}
