package hotkey

import "github.com/sgl-project/sglang-omni/Voxt/internal/settings"

// HotkeysOf is a feature's bindings in f.
func HotkeysOf(f settings.Features, feature string) []settings.Hotkey {
	switch feature {
	case Translate:
		return f.Translate.Hotkeys
	case Rewrite:
		return f.Rewrite.Hotkeys
	case PasteLast:
		return setHotkey(f.PasteLast)
	case CancelID:
		return setHotkey(f.Cancel)
	case Note:
		return setHotkey(f.Note)
	case Task:
		if !f.TasksOn {
			return nil
		}
		return setHotkey(f.Task)
	case SGLive:
		if !f.SGLive.On {
			return nil
		}
		return setHotkey(f.SGLive.Shortcut)
	case Meeting:
		return f.Meeting.Hotkeys
	}
	if slot, ok := SessionSlot(feature); ok {
		if !f.SessionsOn || f.Sessions[slot].Keys == "" {
			return nil
		}
		return []settings.Hotkey{f.Sessions[slot]}
	}
	return f.Transcribe.Hotkeys
}

// setHotkey is h alone, none when it has no keys.
func setHotkey(h settings.Hotkey) []settings.Hotkey {
	if h.Keys == "" {
		return nil
	}
	return []settings.Hotkey{h}
}
