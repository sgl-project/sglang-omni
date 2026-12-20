//go:build !windows

package omni

import "time"

// DefaultStartTimeout is Config.StartTimeout's zero value. Voxt's: a cold
// first load compiles Metal kernels.
const DefaultStartTimeout = 180 * time.Second

// platformEnv is what the servers' environment env gets on this platform:
// nothing.
func platformEnv(env []string, binary string) []string { return nil }

// Runs reports whether this platform's runtime serves model id: every
// model.
func Runs(id string) bool { return true }
