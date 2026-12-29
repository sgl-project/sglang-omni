//go:build !darwin

package macx

// WatchShortcutWindow is only available on macOS.
func WatchShortcutWindow(func(code int, flags uint64)) func() { return func() {} }
