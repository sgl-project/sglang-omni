package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestSGLiveStopShortcutRow(t *testing.T) {
	b := newBarApp(t, "")
	state := b.sgliveSettingsModel()
	if state.StopKey.ID != hotkey.ID(hotkey.SGLiveStop, 0) || state.StopKey.Text != "Esc" {
		t.Fatalf("default stop row = %+v", state.StopKey)
	}
	if len(state.StopProblems) != 0 {
		t.Fatalf("default stop conflicts = %v", state.StopProblems)
	}

	b.saveKeys(hotkey.SGLiveStop, 0, "Control+Option+Escape")
	if got := b.prefs.Features.SGLive.StopShortcut; got.Keys != "Control+Option+Escape" || got.Trigger != settings.TriggerTap {
		t.Fatalf("saved stop shortcut = %+v", got)
	}
	state = b.sgliveSettingsModel()
	if state.StopKey.Text != uitext.HotkeyText("Control+Option+Escape") {
		t.Fatalf("custom stop row = %+v", state.StopKey)
	}

	b.updateSettings(func(s *settings.Settings) {
		s.Features.SGLive.Shortcut = settings.Hotkey{Keys: "Control+Option+Escape", Trigger: settings.TriggerTap}
	})
	state = b.sgliveSettingsModel()
	if len(state.StopProblems) != 0 {
		t.Fatalf("sharing the open shortcut was refused: %v", state.StopProblems)
	}

	b.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+Escape", Trigger: settings.TriggerTap}}
	})
	state = b.sgliveSettingsModel()
	if saved := b.prefs.Features.SGLive.StopShortcut.Keys; saved != "" || state.StopKey.Text != "Esc" {
		t.Fatalf("it did not go back to Esc for another feature with these keys: saved %q, %+v", saved, state.StopKey)
	}
}
