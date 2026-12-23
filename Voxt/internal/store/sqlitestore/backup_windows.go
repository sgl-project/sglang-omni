package sqlitestore

import "syscall"

func backupSymbols(path string) (func(string) (uintptr, error), func(), error) {
	h, err := syscall.LoadLibrary(path)
	if err != nil {
		return nil, nil, err
	}
	return func(n string) (uintptr, error) { return syscall.GetProcAddress(h, n) }, func() { _ = syscall.FreeLibrary(h) /* Drop our own reference only. */ }, nil
}
