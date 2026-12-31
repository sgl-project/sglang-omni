//go:build !darwin && !windows

package main

import (
	"os"
	"path/filepath"
	"strings"
)

func running() (bool, error) {
	files, err := filepath.Glob("/proc/[0-9]*/comm")
	if err != nil {
		return false, err
	}
	for _, p := range files {
		b, e := os.ReadFile(p)
		if e == nil && clientName(strings.TrimSpace(string(b))) {
			return true, nil
		}
	}
	return false, nil
}

func hideInput(fd uintptr) (func() error, error) {
	return nil, os.ErrInvalid
}
