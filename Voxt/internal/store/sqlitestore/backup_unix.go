//go:build !windows && !(ios && cgo)

package sqlitestore

import (
	"github.com/ebitengine/purego"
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
	h, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, nil, err
	}
	return func(n string) (uintptr, error) { return purego.Dlsym(h, n) }, func() { _ = purego.Dlclose(h) /* Drop our own reference only. */ }, nil
}
