package hotkey

import (
	"reflect"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The defaults and every preset give each feature its own keys.
func TestSettleKeepsPresets(t *testing.T) {
	f := settings.Defaults().Features
	want := f
	if Settle(&f); !reflect.DeepEqual(f, want) {
		t.Errorf("defaults changed: %+v", f)
	}
	for _, preset := range settings.Presets {
		f := settings.Defaults().Features
		settings.ApplyPreset(&f, preset)
		want := f
		if Settle(&f); !reflect.DeepEqual(f, want) {
			t.Errorf("%s: two features share keys: %+v", preset, want)
		}
	}
}

// The first feature keeps keys that several have; copies made before keep theirs.
func TestSettleOrder(t *testing.T) {
	same := []settings.Hotkey{{Keys: "Fn", Trigger: settings.TriggerTap}}
	f := settings.Features{Note: settings.Hotkey{Keys: "Fn"}}
	f.Meeting.Hotkeys = same
	f.Translate.Hotkeys = []settings.Hotkey{{Keys: "F5"}, {Keys: "Fn", Trigger: settings.TriggerDouble}, {Keys: "not a key"}}
	before := f
	Settle(&f)
	if len(f.Meeting.Hotkeys) != 0 || f.Note.Keys != "" || len(f.Translate.Hotkeys) != 3 {
		t.Errorf("settled %+v", f)
	}
	if before.Meeting.Hotkeys[0].Keys != "Fn" {
		t.Error("the copy changed")
	}
}

// SGLive's keys were free while it was off, so a session may have them by now.
func TestSettleSGLive(t *testing.T) {
	same := settings.Hotkey{Keys: "Control+Option+J", Trigger: settings.TriggerTap}
	f := settings.Features{SessionsOn: true, SGLive: settings.SGLive{Shortcut: same}}
	f.Sessions[0] = same
	if Settle(&f); f.Sessions[0] != same || f.SGLive.Shortcut != same {
		t.Errorf("off: %+v, SGLive %+v", f.Sessions[0], f.SGLive.Shortcut)
	}
	f.SGLive.On = true
	if Settle(&f); f.Sessions[0] != same || f.SGLive.Shortcut.Keys != "" {
		t.Errorf("on: %+v, SGLive %+v", f.Sessions[0], f.SGLive.Shortcut)
	}
}

func TestTakenBy(t *testing.T) {
	f := settings.Defaults().Features
	chord, err := Parse(settings.DefaultTranscribe)
	if err != nil {
		t.Fatal(err)
	}
	if got := TakenBy(f, Note, 0, chord); got != Transcribe {
		t.Errorf("Notes: %q", got)
	}
	if got := TakenBy(f, Transcribe, 0, chord); got != "" {
		t.Errorf("its own: %q", got)
	}
	if got := TakenBy(f, Transcribe, 1, chord); got != Transcribe {
		t.Errorf("Transcribe's second: %q", got)
	}
}

// Settings from before keys were one feature's: Voxt's own presets had two
// that shared; the later feature gets the preset's key of now, if it is free.
func TestSettleOldPresets(t *testing.T) {
	tap := func(keys string) settings.Hotkey {
		return settings.Hotkey{Keys: keys, Trigger: settings.TriggerTap}
	}
	f := settings.Features{Note: tap("RightCommand")}
	f.Transcribe.Hotkeys = []settings.Hotkey{tap("Mouse3"), tap("RightCommand")}
	f.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "Mouse3", Trigger: settings.TriggerDouble}}
	taken := f
	if Settle(&f); f.Note != tap("RightOption") || len(f.Rewrite.Hotkeys) != 1 || f.Rewrite.Hotkeys[0] != tap("Fn+Control") {
		t.Errorf("note %+v, ask %+v", f.Note, f.Rewrite.Hotkeys)
	}
	taken.Translate.Hotkeys = []settings.Hotkey{tap("Fn+Control"), tap("RightOption")}
	if Settle(&taken); taken.Note.Keys != "" || len(taken.Rewrite.Hotkeys) != 0 {
		t.Errorf("taken: note %+v, ask %+v", taken.Note, taken.Rewrite.Hotkeys)
	}
}
