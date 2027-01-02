package sqlitestore

import (
	"syscall"

	"github.com/egoist/mygo/plugins/sqlite"
)

func openBackupSymbols() (func(string) (uintptr, error), func(), error) {
	path, err := sqlite.LibraryPath()
	if err != nil {
		return nil, nil, err
	}
	return backupSymbols(path)
}

func backupSymbols(path string) (func(string) (uintptr, error), func(), error) {
	h, err := syscall.LoadLibrary(path)
	if err != nil {
		return nil, nil, err
	}
	return func(n string) (uintptr, error) { return syscall.GetProcAddress(h, n) }, func() { _ = syscall.FreeLibrary(h) /* Drop our own reference only. */ }, nil
}
