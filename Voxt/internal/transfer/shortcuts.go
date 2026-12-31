package transfer

import (
	"encoding/json"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

var keyPaths = []string{
	"features.transcribe.hotkeys", "features.translate.hotkeys", "features.rewrite.hotkeys",
	"features.meeting.hotkeys", "features.note", "features.cancel", "features.pasteLast",
	"features.sessions", "features.sessionsOn", "features.strictShortcuts", "features.returnFinishes",
}

func bindings(k string, b json.RawMessage) ([]settings.Hotkey, bool) {
	switch {
	case strings.HasSuffix(k, ".hotkeys") || k == "features.sessions":
		a, err := strictValue[[]settings.Hotkey](b)
		return a, err == nil && len(a) <= 32 && (k != "features.sessions" || len(a) == 4)
	case k == "features.note" || k == "features.cancel" || k == "features.pasteLast":
		h, err := strictValue[settings.Hotkey](b)
		return []settings.Hotkey{h}, err == nil
	default:
		_, err := strictValue[bool](b)
		return nil, err == nil
	}
}

func validKeys(b json.RawMessage) bool {
	keys, err := strictValue[object](b)
	if err != nil || len(keys) == 0 {
		return false
	}
	for name, value := range keys {
		if !slices.Contains(keyPaths, name) {
			return false
		}
		list, ok := bindings(name, value)
		if !ok {
			return false
		}
		for _, h := range list {
			if !slices.Contains([]string{"", settings.TriggerTap, settings.TriggerDouble, settings.TriggerLong}, h.Trigger) {
				return false
			}
			if h.Keys != "" {
				if _, err := hotkey.Parse(h.Keys); err != nil {
					return false
				}
			}
		}
	}
	return true
}

// The Windows helper calls Alt "Option" and Win "Command". Keep sided
// modifiers. Convert a Mac Command chord only when Control is not taken.
func converted(keys, from, to string) (string, bool) {
	if keys == "" {
		return "", true
	}
	c, err := hotkey.Parse(keys)
	if err != nil {
		return "", false
	}
	k := c.String()
	if to != "windows" {
		return k, true
	}
	if strings.Contains(k, "Fn") {
		return "", false
	}
	if strings.Contains(k, "Command") && !c.ModifierOnly() {
		if from != "macos" || strings.Contains(k, "Control") {
			return "", false
		}
		k = strings.Replace(k, "Command", "Control", 1)
	}
	converted, err := hotkey.Parse(k)
	if err != nil || hotkey.SystemShortcutOn(to, converted) != "" {
		return "", false
	}
	// These chords also matter in an editor or when opening Task Manager.
	// Replacing Command with Control can change the standard modifier
	// order. Validate the normalized chord, including sided variants.
	k = converted.String()
	plain := k
	for _, side := range []string{"Left", "Right"} {
		plain = strings.ReplaceAll(plain, side+"Control", "Control")
		plain = strings.ReplaceAll(plain, side+"Option", "Option")
	}
	switch plain {
	case "Control+F", "Control+P", "Control+Escape", "Control+Option+Delete", "Control+Option+ForwardDelete", "Option+Space":
		return "", false
	}
	return k, true
}

func (l *local) shortcuts(value json.RawMessage, from, to string) (bool, string) {
	keys := as[object](value)
	actions := object{}
	var kept []string
	for _, k := range keyPaths {
		v, ok := keys[k]
		if !ok {
			continue
		}
		if l.version < 4 || (l.version < 6 && (k == "features.sessions" || k == "features.sessionsOn" || k == "features.returnFinishes" || k == "features.strictShortcuts")) {
			kept = append(kept, k)
			continue
		}
		list, ok := bindings(k, v)
		if !ok {
			return false, "invalid-shortcuts"
		}
		if list != nil {
			for n, h := range list {
				list[n].Keys, ok = converted(h.Keys, from, to)
				if !ok {
					break
				}
			}
			if !ok {
				kept = append(kept, k)
				continue
			}
			if strings.HasSuffix(k, ".hotkeys") || k == "features.sessions" {
				v = marshal(list)
			} else {
				v = marshal(list[0])
			}
		}
		actions[k] = v
	}
	tmp := as[object](marshal(l.root))
	for k, v := range actions {
		put(tmp, k, v)
	}
	s, err := settings.Migrate(marshal(tmp))
	if err != nil || len(hotkey.Check(s.Features)) != 0 {
		return false, "shortcut-conflict"
	}
	for k, v := range actions {
		l.set(k, v)
	}
	if len(kept) > 0 {
		return len(actions) > 0, "keys-kept " + strings.Join(kept, ",")
	}
	return len(actions) > 0, ""
}
