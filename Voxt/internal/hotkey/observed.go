package hotkey

import (
	"fmt"
	"strings"
)

// ObservedChord formats a local macOS key event for the test window. Use the
// same physical codes and device-side masks as the helper, never typed text.
func ObservedChord(code int, flags uint64) string {
	var parts []string
	// Fn's flag is also set on function and navigation keys.
	if flags&nsModFn != 0 && (code < 64 || code == 65) {
		parts = append(parts, "Fn")
	}
	for _, m := range []struct {
		name                string
		common, left, right uint64
	}{
		{"Control", nsModControl, 1, 0x2000}, {"Option", nsModOption, 0x20, 0x40},
		{"Shift", nsModShift, 2, 4}, {"Command", nsModCommand, 8, 16},
	} {
		switch flags & (m.left | m.right) {
		case m.left:
			parts = append(parts, "Left"+m.name)
		case m.right:
			parts = append(parts, "Right"+m.name)
		default:
			if flags&m.common != 0 {
				parts = append(parts, m.name)
			}
		}
	}
	if code >= 0 {
		key := ""
		for name, c := range keyCodes {
			if code == c {
				key = name
				break
			}
		}
		if key == "" {
			key = fmt.Sprintf("#%d", code)
		}
		parts = append(parts, key)
	}
	return strings.Join(parts, "+")
}
