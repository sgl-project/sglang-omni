//go:build !windows

package sglivetest

import (
	"os"
	"syscall"
)

func alive(pid int) bool {
	process, err := os.FindProcess(pid)
	return err == nil && process.Signal(syscall.Signal(0)) == nil
}
