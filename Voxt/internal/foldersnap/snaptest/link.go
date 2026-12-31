// Package snaptest supplies native directory aliases to filesystem tests.
package snaptest

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"syscall"
)

// LinkDir exercises the same alias and retargeting checks on Windows
// accounts that cannot make symlinks. A local NTFS directory junction
// requires neither Developer Mode nor administrative privileges.
func LinkDir(target, name string) error {
	err := os.Symlink(target, name)
	if runtime.GOOS != "windows" || !errors.Is(err, syscall.Errno(1314)) {
		return err
	}
	ps := filepath.Join(os.Getenv("SystemRoot"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
	cmd := exec.Command(ps, "-NoProfile", "-NonInteractive", "-Command",
		"New-Item -ItemType Junction -Path $env:VOXT_TEST_LINK -Target $env:VOXT_TEST_TARGET -ErrorAction Stop | Out-Null")
	cmd.Env = append(os.Environ(), "VOXT_TEST_LINK="+name, "VOXT_TEST_TARGET="+target)
	if output, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("create test junction: %w: %s", err, output)
	}
	got, err := os.Stat(name)
	want, statErr := os.Stat(target)
	if err != nil || statErr != nil || !os.SameFile(got, want) {
		return fmt.Errorf("invalid test junction: %s", name)
	}
	return nil
}
