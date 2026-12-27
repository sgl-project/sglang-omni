package settings

import "testing"

func TestSGLiveStopShortcutDefaultsToEscape(t *testing.T) {
	if got := SGLiveStopShortcut(SGLive{}); got != "Escape" || DefaultSGLiveStop != "Escape" {
		t.Fatalf("default stop shortcut = %q", got)
	}
	custom := SGLive{StopShortcut: Hotkey{Keys: "Option+Escape"}}
	if got := SGLiveStopShortcut(custom); got != "Option+Escape" {
		t.Fatalf("custom stop shortcut = %q", got)
	}
}

func TestSGLiveStopShortcutIsNormalized(t *testing.T) {
	s := Defaults()
	s.Features.SGLive.StopShortcut = Hotkey{Keys: " Option+Escape ", Trigger: TriggerLong}
	s = normalize(s)
	got := s.Features.SGLive.StopShortcut
	if got.Keys != "Option+Escape" || got.Trigger != TriggerTap {
		t.Fatalf("normalized stop shortcut = %+v", got)
	}
}
