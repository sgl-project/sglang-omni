//go:build !windows

package sglive

import "syscall"

var systemVariables = []string{"HOME", "USER", "TMPDIR", "LANG"}

func systemPath() string { return "/usr/bin:/bin:/usr/sbin:/sbin" }

var noConsole *syscall.SysProcAttr // only Windows opens one
