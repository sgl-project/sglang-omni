package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// tipKeys is a shortcut as tooltips write it: ⌃ Right ⌥, ⌘ K.
func tipKeys(keys string) string { return strings.Join(uitext.HotkeyParts(keys), " ") }
