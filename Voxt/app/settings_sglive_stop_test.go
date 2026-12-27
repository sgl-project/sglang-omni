package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSGLiveStopShortcutRow(t *testing.T) {
	b := newBarApp(t, "")
	state := b.sgliveSettingsModel()
	if state.StopKey.ID != sgliveStopID || state.StopKey.Text != "Esc" {
		t.Fatalf("default stop row = %+v", state.StopKey)
	}
	if len(state.StopProblems) != 0 {
		t.Fatalf("default stop conflicts = %v", state.StopProblems)
	}

	b.saveKeys(sgliveStopID, 0, "Option+Escape")
	if got := b.prefs.Features.SGLive.StopShortcut; got.Keys != "Option+Escape" || got.Trigger != settings.TriggerTap {
		t.Fatalf("saved stop shortcut = %+v", got)
	}
	state = b.sgliveSettingsModel()
	if state.StopKey.Text != "⌥Esc" {
		t.Fatalf("custom stop row = %+v", state.StopKey)
	}

	b.updateSettings(func(s *settings.Settings) {
		s.Features.SGLive.Shortcut = settings.Hotkey{Keys: "Option+Escape", Trigger: settings.TriggerTap}
	})
	state = b.sgliveSettingsModel()
	if len(state.StopProblems) != 0 {
		t.Fatalf("sharing the open shortcut was refused: %v", state.StopProblems)
	}

	b.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Option+Escape", Trigger: settings.TriggerTap}}
	})
	state = b.sgliveSettingsModel()
	if len(state.StopProblems) == 0 {
		t.Fatal("another feature with the stop shortcut produced no conflict")
	}
}
