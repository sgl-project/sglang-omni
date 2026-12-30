// Package harnesstest writes stand-ins of a DeepSeek Harness installation
// for tests, as each system lays one out. They are never signed.
package harnesstest

import (
	"os"
	"path/filepath"
	"testing"
)

// Desktop writes an installation of version in root (Applications, or the
// Programs folder on Windows) and returns its CLI, as harness.FindRuntime
// does. It returns the error, for a stand-in installer that runs apart
// from the test's goroutine.
func Desktop(t testing.TB, root, version string) (string, error) {
	t.Helper()
	bin, info, data := layout(t, root, version)
	for _, dir := range []string{filepath.Dir(bin), filepath.Dir(info)} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", err
		}
	}
	if err := os.WriteFile(info, []byte(data), 0o600); err != nil {
		return "", err
	}
	return bin, os.WriteFile(bin, nil, 0o755)
}
