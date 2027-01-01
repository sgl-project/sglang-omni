//go:build !windows

package main

import "runtime"

// readPlatformSysInfo names a system readSysInfo has no branch for.
func readPlatformSysInfo(s *sysInfo) { s.OS = runtime.GOOS }
