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
	case SGLiveStop:
		if !f.SGLive.On {
			return nil
		}
		return setHotkey(f.SGLive.StopShortcut)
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

// SGLiveStopKeys are the keys that stop SGLive: Esc unless the user chose others
// that work.
func SGLiveStopKeys(f settings.Features) string {
	c, err := Parse(f.SGLive.StopShortcut.Keys)
	if err != nil || !f.SGLive.On || Refused(c) || TakenBy(f, SGLiveStop, 0, c) != "" {
		return settings.DefaultCancel
	}
	return c.String()
}

// SGLiveSharesKeys reports whether one shortcut opens and stops SGLive.
func SGLiveSharesKeys(f settings.Features) bool {
	c, err := Parse(f.SGLive.Shortcut.Keys)
	return err == nil && c.String() == SGLiveStopKeys(f)
}

// mayShare reports whether two features may have the same keys: only SGLive's
// two, as one press never does both.
func mayShare(one, other string, a, b Chord) bool {
	return a.Equal(b) && (one == SGLive && other == SGLiveStop || one == SGLiveStop && other == SGLive)
}

// setHotkey is h alone, none when it has no keys.
func setHotkey(h settings.Hotkey) []settings.Hotkey {
	if h.Keys == "" {
		return nil
	}
	return []settings.Hotkey{h}
}
