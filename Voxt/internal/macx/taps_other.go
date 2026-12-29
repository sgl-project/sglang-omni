//go:build !darwin

package macx

// ShortcutListeners is only available on macOS.
func ShortcutListeners(modifiersOnly bool) []string { return nil }
