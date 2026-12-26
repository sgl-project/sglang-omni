package sglive

import (
	"os"
	"path/filepath"
	"syscall"

	"golang.org/x/sys/windows"
)

// systemVariables are where Python and the libraries of Windows find their folders.
var systemVariables = []string{"SYSTEMROOT", "WINDIR", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "TEMP", "TMP"}

func systemPath() string {
	root := os.Getenv("SYSTEMROOT")
	return filepath.Join(root, "System32") + ";" + root
}

// noConsole: Python is a console program, and Voxt has no console to share.
var noConsole = &syscall.SysProcAttr{CreationFlags: windows.CREATE_NO_WINDOW}
