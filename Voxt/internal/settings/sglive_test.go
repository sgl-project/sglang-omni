package settings

import "testing"

func TestSGLiveStopShortcutIsNormalized(t *testing.T) {
	s := Defaults()
	s.Features.SGLive.StopShortcut = Hotkey{Keys: " Option+Escape ", Trigger: TriggerLong}
	s = normalize(s)
	got := s.Features.SGLive.StopShortcut
	if got.Keys != "Option+Escape" || got.Trigger != TriggerTap {
		t.Fatalf("normalized stop shortcut = %+v", got)
	}
}
