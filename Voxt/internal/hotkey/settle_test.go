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

// Settings from before keys were one feature's: the first feature keeps the
// keys, and the later one gets no others in their place.
func TestSettleOldPresets(t *testing.T) {
	tap := func(keys string) settings.Hotkey {
		return settings.Hotkey{Keys: keys, Trigger: settings.TriggerTap}
	}
	f := settings.Features{Note: tap("RightCommand")}
	f.Transcribe.Hotkeys = []settings.Hotkey{tap("Mouse3"), tap("RightCommand")}
	f.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "Mouse3", Trigger: settings.TriggerDouble}}
	if Settle(&f); len(f.Transcribe.Hotkeys) != 2 || f.Note.Keys != "" || len(f.Rewrite.Hotkeys) != 0 {
		t.Errorf("transcribe %+v, note %+v, ask %+v", f.Transcribe.Hotkeys, f.Note, f.Rewrite.Hotkeys)
	}
}
