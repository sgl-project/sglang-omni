package main

import (
	"errors"
	"runtime"
	"testing"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/cues"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/winsound"
)

// TestCueOutputOnWindows: on Windows the cues play on winsound, not on
// actnowkit's output, which is silent there (#6048: no sound when a
// recording started or stopped). The output decodes a WAV once and plays
// it at the cue's volume; it has no Mac system sounds.
func TestCueOutputOnWindows(t *testing.T) {
	out := platformCueOutput()
	if runtime.GOOS == "windows" {
		if _, ok := out.(*pcmOutput); !ok {
			t.Fatalf("windows cues play on %T", out)
		}
	} else if out != nil {
		t.Fatalf("%s cues play on %T, want actnowkit's", runtime.GOOS, out)
	}

	o := newPCMOutput()
	var rates []int
	var volumes []float64
	o.play = func(left, right []float32, rate int, volume float64) (*winsound.Voice, error) {
		if len(left) == 0 || len(left) != len(right) {
			t.Errorf("played %d and %d samples", len(left), len(right))
		}
		rates, volumes = append(rates, rate), append(volumes, volume)
		return &winsound.Voice{}, nil
	}
	if _, err := o.Play("start", 1); err == nil {
		t.Error("played a sound that is not loaded")
	}
	if err := o.Load("start", sounds.ToneWAV(880, 0.1, 0.5)); err != nil {
		t.Fatal(err)
	}
	if err := o.Load("start", []byte("not a wav")); err != nil {
		t.Errorf("loading a key again: %v", err)
	}
	if _, err := o.Play("start", 0.7); err != nil {
		t.Fatal(err)
	}
	if len(rates) != 1 || rates[0] != sounds.EngineRate || volumes[0] != 0.7 {
		t.Errorf("played at %v Hz, volume %v", rates, volumes)
	}
	if err := o.Load("other", []byte("not a wav")); err == nil {
		t.Error("loaded a file that is not a WAV")
	}
	if _, err := o.PlaySystem("Pop", 1); !errors.Is(err, errNoSystemSound) {
		t.Errorf("system sound: %v", err)
	}
}

// TestDefaultCuesPlayOnWindowsOutput: with the default settings, the
// start and stop cues of a build without the family's sounds are Voxt's
// own WAVs on Windows, which its output plays, not the events' fallback,
// the Mac's Pop and Tink, which it cannot. A Mac system sound brought in
// the settings plays Voxt's cue too; None stays None.
func TestDefaultCuesPlayOnWindowsOutput(t *testing.T) {
	cat, err := cues.Load(nil, "sounds")
	if err != nil {
		t.Fatal(err)
	}
	o := newPCMOutput()
	var played []int
	o.play = func(left, right []float32, rate int, volume float64) (*winsound.Voice, error) {
		played = append(played, len(left))
		return &winsound.Voice{}, nil
	}
	player := sounds.NewPlayer(cat, o)
	was := cueOutput
	cueOutput = o
	defer func() { cueOutput = was }()
	prefs := func(start, stop string) sounds.Prefs {
		a := &app{prefs: settings.Defaults(), soundCat: cat}
		a.prefs.Audio.StartSound, a.prefs.Audio.StopSound = start, stop
		return a.soundPrefs()
	}
	for _, c := range []struct{ start, stop string }{{"", ""}, {sounds.System("Pop"), sounds.System("Tink")}} {
		p := prefs(c.start, c.stop)
		for _, event := range []sounds.Event{recordStartEvent, recordStopEvent} {
			target, err := player.PlayEvent(event, p)
			if err != nil || target.Kind != sounds.KindCatalog {
				t.Errorf("%q, %q: %s plays %+v, %v", c.start, c.stop, event.ID, target, err)
			}
		}
	}
	if len(played) != 4 || played[0] == 0 {
		t.Errorf("played %v, want four cues", played)
	}
	p := prefs(sounds.None, "")
	if target := p.Target(cat, recordStartEvent); target.Kind != sounds.KindNone {
		t.Errorf("None plays %+v", target)
	}
}
