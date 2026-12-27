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

// SGLive's two shortcuts may be the same, and no other two.
func TestSGLiveStopKeys(t *testing.T) {
	f := settings.Defaults().Features
	f.SGLive = settings.SGLive{On: true, Shortcut: settings.Hotkey{Keys: "Control+Option+S"}}
	for keys, want := range map[string]string{
		"": "Escape", "Escape": "Escape", "Option+Escape": "Option+Escape", "alt+esc": "Option+Escape", "F6": "F6", "Mouse4": "Mouse4",
		"RightControl": "RightControl", "Control+Option+S": "Control+Option+S",
		"S": "Escape", "no key": "Escape", "LeftControl+Option+S": "Escape", settings.DefaultTranscribe: "Escape",
	} {
		f.SGLive.StopShortcut.Keys = keys
		if got := SGLiveStopKeys(f); got != want {
			t.Errorf("%q stops with %q, want %q", keys, got, want)
		}
		if shares := SGLiveSharesKeys(f); shares != (keys == "Control+Option+S") {
			t.Errorf("%q: shares %t", keys, shares)
		}
	}
	same := f
	same.SGLive.StopShortcut = same.SGLive.Shortcut
	if Settle(&same); same.SGLive.StopShortcut.Keys == "" || len(ProblemsOf(Check(same), SGLiveStop)) > 0 {
		t.Errorf("settled %+v, problems %+v", same.SGLive, Check(same))
	}
	f.SGLive.StopShortcut = settings.Hotkey{Keys: settings.DefaultTranscribe}
	if len(ProblemsOf(Check(f), SGLiveStop)) != 1 {
		t.Errorf("problems %+v", Check(f))
	}
	if Settle(&f); f.SGLive.StopShortcut.Keys != "" {
		t.Errorf("it kept the keys of Transcribe: %+v", f.SGLive)
	}
	f.SGLive.StopShortcut.Keys = "Option+Escape"
	chord, _ := Parse("Option+Escape")
	if got := TakenBy(f, Note, 0, chord); got != SGLiveStop {
		t.Errorf("Notes could take it: %q", got)
	}
	f.SGLive.On = false
	if SGLiveStopKeys(f) != "Escape" || TakenBy(f, Note, 0, chord) != "" {
		t.Error("it keeps its keys while SGLive is off")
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
