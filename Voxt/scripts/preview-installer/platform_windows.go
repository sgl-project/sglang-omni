package main

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"golang.org/x/sys/windows"
)

func redirected(info os.FileInfo) bool {
	d, ok := info.Sys().(*syscall.Win32FileAttributeData)
	return !ok || d.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT != 0
}

func userPath(path string) bool {
	local, err := windows.KnownFolderPath(windows.FOLDERID_LocalAppData, 0)
	return err == nil && strings.EqualFold(path, filepath.Join(local, "Programs", "Voxt Preview"))
}

func busy(path string) bool {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return true
	}
	h, err := windows.CreateFile(name, windows.GENERIC_READ|windows.GENERIC_WRITE, 0, nil, windows.OPEN_EXISTING, windows.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return true
	}
	windows.CloseHandle(h)
	return false
}
