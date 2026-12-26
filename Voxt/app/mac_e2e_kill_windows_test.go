//go:build windows

package main

import (
	"os"

	"golang.org/x/sys/windows"
)

// e2eProcessAlive reports whether pid runs (Windows has no signal 0: the
// process's exit code answers it). The tests only run on a Mac; the
// build must still compile here.
func e2eProcessAlive(pid int) bool {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return false
	}
	var code uint32
	err = windows.GetExitCodeProcess(h, &code)
	windows.CloseHandle(h)
	return err == nil && code == 259 // STILL_ACTIVE
}

// e2eForceKill terminates pid.
func e2eForceKill(pid int) error {
	p, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return p.Kill()
}
