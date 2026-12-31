//go:build !windows

package main

import (
	"os"
	"syscall"
)

func singleLink(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Nlink == 1
}

func redirected(info os.FileInfo) bool { return info.Mode()&os.ModeSymlink != 0 }
func userPath(string) bool             { return false }
func busy(string) bool                 { return false }
