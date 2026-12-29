//go:build !windows

package main

import "os"

func redirected(info os.FileInfo) bool { return info.Mode()&os.ModeSymlink != 0 }
func userPath(string) bool             { return false }
func busy(string) bool                 { return false }
