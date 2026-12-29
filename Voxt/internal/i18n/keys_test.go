package i18n

import "testing"

func TestKeysAreWrittenAsTheSystemDoes(t *testing.T) {
	for mac, windows := range map[string]string{
		"⌘V": "Ctrl+V", "⇧⌘L": "Ctrl+Shift+L", "⌘1 … ⌘6": "Ctrl+1 … Ctrl+6", "⌘↵": "Ctrl+Enter", "⌘⏎": "Ctrl+Enter", "⌘.": "Ctrl+.", "Esc": "Esc",
	} {
		if got := keysOn("windows", mac); got != windows {
			t.Errorf("%s on Windows: got %q, want %q", mac, got, windows)
		}
		if got := keysOn("darwin", mac); got != mac {
			t.Errorf("%s on macOS: got %q", mac, got)
		}
	}
}
