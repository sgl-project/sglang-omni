//go:build !windows

package main

import "syscall"

// e2eProcessAlive reports whether pid runs (signal 0).
func e2eProcessAlive(pid int) bool { return syscall.Kill(pid, 0) == nil }

// e2eForceKill terminates pid (SIGKILL).
func e2eForceKill(pid int) error { return syscall.Kill(pid, syscall.SIGKILL) }
