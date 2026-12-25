package sglive

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// RiskyKey reports whether a shortcut asks the user first, whatever it
// presses: one that deletes, closes, quits or sends. It is the gateway's
// is_risky_key; testdata/risk_keys.json holds both to the same answers.
func RiskyKey(key string) bool {
	modifiers, last := splitShortcut(key)
	keys := append(slices.Clone(modifiers), last)
	has := func(in []string, names ...string) bool {
		return slices.ContainsFunc(in, func(k string) bool { return slices.Contains(names, k) })
	}
	command := has(modifiers, "cmd", "command", "meta", "controlormeta")
	switch {
	case slices.ContainsFunc(keys, func(k string) bool { return strings.Contains(k, "delete") }):
		return true
	case len(modifiers) > 0 && has(keys, "enter", "return", "numpadenter"):
		return true
	case has(modifiers, "alt") && has(keys, "f4"):
		return true
	case command && has(keys, "w", "q", "backspace"):
		return true
	case command && has(modifiers, "shift") && has(keys, "d"): // Send in Apple Mail
		return true
	}
	return command && has(modifiers, "option", "alt") && has(keys, "esc", "escape")
}

// deletesLine reports whether key is plain Command+Backspace, which only
// deletes a line inside a text field: the gateway's is_line_delete_key.
func deletesLine(key string) bool {
	modifiers, last := splitShortcut(key)
	return len(modifiers) > 0 && last == "backspace" &&
		!slices.ContainsFunc(modifiers, func(m string) bool { return m != "cmd" && m != "command" && m != "meta" })
}

// backspace reports whether key is Backspace alone, which outside a text field
// deletes what is selected, as Delete does: the gateway's is_backspace.
func backspace(key string) bool {
	modifiers, last := splitShortcut(key)
	return len(modifiers) == 0 && last == "backspace"
}

// keyAsks reports whether key asks first, at what screen.target found.
func keyAsks(key string, target proto.ScreenTargetResult) bool {
	switch {
	case Risky(target.Labels, ""):
		return true
	case backspace(key) || deletesLine(key):
		return !target.Editable
	}
	return RiskyKey(key)
}

// pressesFocus reports whether key presses what has the focus, or the default button: the helper's KeyCombo.presses.
func pressesFocus(key string) bool {
	modifiers, last := splitShortcut(key)
	return slices.ContainsFunc(append(slices.Clone(modifiers), last), func(k string) bool {
		return slices.Contains([]string{"enter", "return", "numpadenter", "space"}, k)
	})
}

// keyNames are other names of the same key, or of one that does the same.
var keyNames = map[string]string{
	"command": "cmd", "meta": "cmd", "control": "ctrl", "option": "alt",
	"return": "enter", "numpadenter": "enter", "escape": "esc", "delete": "backspace",
}

// sameKey is equal for all the ways to write one shortcut.
func sameKey(key string) string {
	modifiers, last := splitShortcut(key)
	keys := append(slices.Clone(modifiers), last)
	for i, name := range keys {
		if same, ok := keyNames[name]; ok {
			keys[i] = same
		}
	}
	slices.Sort(keys)
	return strings.Join(keys, "+")
}

// splitShortcut cuts "Command+l" into what is held and the last key, in lower
// case. A "+" at the end is a key of its own.
func splitShortcut(combo string) (modifiers []string, key string) {
	clean := func(s string) string { return strings.ToLower(strings.TrimSpace(s)) }
	combo = clean(combo)
	if combo == "+" {
		return nil, "+"
	}
	literal := false
	if before, ok := strings.CutSuffix(combo, "+"); ok {
		if before = strings.TrimSpace(before); strings.HasSuffix(before, "+") {
			combo, literal = strings.TrimSuffix(before, "+"), true
		}
	}
	parts := strings.Split(combo, "+")
	for i := range parts {
		parts[i] = clean(parts[i])
	}
	if literal {
		return parts, "+"
	}
	key = parts[len(parts)-1]
	if key == "plus" {
		key = "+"
	}
	return parts[:len(parts)-1], key
}
