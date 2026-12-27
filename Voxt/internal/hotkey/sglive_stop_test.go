package hotkey

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSGLiveStopShortcutSaveAndOpenSharing(t *testing.T) {
	f := settings.Features{SGLive: settings.SGLive{
		On: true, Shortcut: settings.Hotkey{Keys: "Option+Escape"},
	}}
	SetKeys(&f, SGLiveStop, 0, "Option+Escape")
	if got := f.SGLive.StopShortcut; got.Keys != "Option+Escape" || got.Trigger != settings.TriggerTap {
		t.Fatalf("saved stop shortcut = %+v", got)
	}
	chord, err := Parse("Option+Escape")
	if err != nil {
		t.Fatal(err)
	}
	if other := TakenBy(f, SGLiveStop, 0, chord); other != "" {
		t.Fatalf("sharing the open shortcut was refused by %s", other)
	}
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Option+Escape"}}
	if other := TakenBy(f, SGLiveStop, 0, chord); other != Transcribe {
		t.Fatalf("another feature's shortcut was not reported: %q", other)
	}
}
