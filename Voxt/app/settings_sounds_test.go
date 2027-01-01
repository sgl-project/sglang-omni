package main

import (
	"slices"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/cues"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// soundsRig is Settings → Audio with the previews recorded ("tally" when
// one starts, "-tally" when it is stopped; system sounds by name) and the
// clock of a.later in the test's hands.
type soundsRig struct {
	*app
	tt    *ui.Tester
	ft    *fakeTimers
	plays []string
}

func newSoundsRig(t *testing.T) *soundsRig {
	a, _, tt := newTestApp(t)
	r := &soundsRig{app: a, tt: tt}
	r.ft = new(fakeTimers).install(a)
	a.now = r.ft.clock
	a.startSound = func(s sounds.Target) func() {
		r.plays = append(r.plays, s.Name)
		return func() { r.plays = append(r.plays, "-"+s.Name) }
	}
	tt.SetSize(windowWidth, 1400)
	a.navigate("/settings/audio")
	frames(tt)
	if title, ok := tt.Find("Sounds"); ok { // the section at the top of the dialog (600 high), all of it in view
		tt.Scroll(windowWidth/2, 700, 0, title.Y-450)
		frames(tt)
	}
	return r
}

func (r *soundsRig) takePlays() []string {
	p := r.plays
	r.plays = nil
	return p
}

// TestSoundSource: Sound lists the pairs this build has, Soft (Pebble →
// Nib) chosen by default. The switch turns the sounds off, hides the rest,
// and gives the default pair back. macOS sounds, from the settings file,
// still play.
func TestSoundSource(t *testing.T) {
	r := newSoundsRig(t)
	for _, s := range []string{"Start and stop sounds", "Sound", "Soft", "Volume"} {
		if !has(r.tt, s) {
			t.Fatalf("no %q: %q", s, firstTexts(r.tt))
		}
	}
	clickControl(t, r.tt, "Sound")
	for _, s := range []string{"Kalimba", "Wood", "Vibraphone", "Beep"} {
		if !has(r.tt, s) {
			t.Errorf("no %q to choose: %q", s, r.tt.Texts())
		}
	}
	r.tt.Key(0, ui.KeyEscape)
	if has(r.tt, "Switch") {
		t.Errorf("a pair this build lacks: %q", firstTexts(r.tt))
	}
	r.updateSettings(func(s *settings.Settings) { s.Audio.StartSound, s.Audio.StopSound = "system:Pop", "system:Tink" })
	if r.soundSource() != soundSystem || r.cueTarget(startCue).Name != "Pop" {
		t.Errorf("macOS sounds from the settings file: %v, %+v", r.soundSource(), r.cueTarget(startCue))
	}
	clickControl(t, r.tt, "Start and stop sounds")
	if r.settings.Get().Audio.Sounds || has(r.tt, "Volume") {
		t.Fatalf("off: %+v %q", r.settings.Get().Audio, firstTexts(r.tt))
	}
	clickControl(t, r.tt, "Start and stop sounds")
	if s := r.settings.Get().Audio; !s.Sounds || s.StartSound != "" || s.StopSound != "" {
		t.Errorf("on again: %+v", s)
	}
}

// TestSoundPairs: choosing a pair keeps its two sounds and plays them one
// after the other; ▶ plays the chosen pair again and stops it while it
// plays; a choice that is no pair shows as Your choice.
func TestSoundPairs(t *testing.T) {
	r := newSoundsRig(t)
	chooseOption(t, r.tt, "Sound", "Beep")
	if s := r.settings.Get().Audio; s.StartSound != "tally" || s.StopSound != "wrap" {
		t.Fatalf("Beep: %+v", s)
	}
	if p := r.takePlays(); !slices.Equal(p, []string{"tally"}) {
		t.Fatalf("plays %q", p)
	}
	r.ft.advance(350*time.Millisecond + pairGap) // Tally's audible part, then the gap
	if p := r.takePlays(); !slices.Equal(p, []string{"-tally", "wrap"}) {
		t.Fatalf("then %q", p)
	}
	chooseOption(t, r.tt, "Sound", "Soft")
	click(t, r.tt, "Stop Soft")
	click(t, r.tt, "Play Soft")
	// The preview runs on the rig's clock, so it has Pebble's 230 ms left
	// no matter how long the wall clock took (CI's frames take longer).
	if ch, left := r.previewPlayingAt(r.ft.clock()); ch != "pebble" || left != 230*time.Millisecond || !has(r.tt, "Stop Soft") {
		t.Fatalf("playing %q %v", ch, left)
	}
	click(t, r.tt, "Stop Soft")
	if ch, _ := r.previewPlayingAt(r.ft.clock()); ch != "" || !has(r.tt, "Play Soft") {
		t.Errorf("stopped %q", ch)
	}
	r.chooseSounds("chime", "tink")
	frames(r.tt)
	if !has(r.tt, "Your choice") || !has(r.tt, "Chime → Tink") {
		t.Errorf("no Your choice: %q", firstTexts(r.tt))
	}
}

// TestSoundSourceWithoutFamily: in a build without the family's sounds,
// Built-in chooses the first pair the build has, Voxt's Kalimba, not the
// default Soft it lacks (which would play macOS's Pop and Tink).
func TestSoundSourceWithoutFamily(t *testing.T) {
	r := newSoundsRig(t)
	cat, err := cues.Load(nil, "sounds")
	if err != nil {
		t.Fatal(err)
	}
	r.soundCat, r.cuePlayer = cat, sounds.NewPlayer(cat, sounds.Silent{})
	r.setSoundSource(soundSystem)
	r.setSoundSource(soundBuiltIn)
	if s := r.settings.Get().Audio; s.StartSound != "soft-kalimba-start" || s.StopSound != "soft-kalimba-stop" {
		t.Errorf("Built-in without the family's sounds: %q, %q", s.StartSound, s.StopSound)
	}
	r.setSoundSource(soundBuiltIn) // a choice the build has stays
	if s := r.settings.Get().Audio; s.StartSound != "soft-kalimba-start" {
		t.Errorf("Built-in again: %q", s.StartSound)
	}
}

// TestSoundsVolume: Volume is Quiet, Medium or Loud; a volume between
// them, from the settings file, is kept and plays as it is. At 0 the
// sounds are off.
func TestSoundsVolume(t *testing.T) {
	r := newSoundsRig(t)
	r.updateSettings(func(s *settings.Settings) { s.Audio.SoundVolume = 40 })
	if v := r.cueTarget(startCue).Volume; v != 0.4 {
		t.Fatalf("volume %v", v)
	}
	frames(r.tt)
	if v := r.settings.Get().Audio.SoundVolume; v != 40 {
		t.Errorf("showing the row changed the volume to %d", v)
	}
	last := 0
	for _, level := range []string{"Quiet", "Medium", "Loud"} {
		click(t, r.tt, level)
		v := r.settings.Get().Audio.SoundVolumeOrDefault()
		if v <= last {
			t.Errorf("%s is %d%%, not above %d%%", level, v, last)
		}
		last = v
	}
	if last != 100 {
		t.Errorf("Loud is %d%%", last)
	}
	// 0 is off, and Built-in unmutes.
	r.setSoundVolume(0)
	if r.soundSource() != soundNone {
		t.Fatalf("muted: %v", r.soundSource())
	}
	r.setSoundSource(soundBuiltIn)
	if v := r.settings.Get().Audio.SoundVolumeOrDefault(); v != settings.DefaultSoundVolume {
		t.Errorf("unmuted to %d", v)
	}
}

// TestSoundsTryAccent: Try shows the accent while the sound is heard (at
// least previewMin), and a second Try keeps it on until its own end.
func TestSoundsTryAccent(t *testing.T) {
	r := newSoundsRig(t)
	try := func() {
		r.previewSound(recordStartEvent, r.soundPrefs().Choice(recordStartEvent), recordStartEvent.ID)
	}
	try()
	if r.sounds.previewing != recordStartEvent.ID || !slices.Equal(r.takePlays(), []string{"pebble"}) {
		t.Fatal("Try did not play Pebble")
	}
	r.ft.advance(previewMin - 1)
	if r.sounds.previewing == "" {
		t.Fatal("the accent went before previewMin")
	}
	try()
	r.ft.advance(1)
	if r.sounds.previewing == "" {
		t.Fatal("the first preview's timer ended the second's accent")
	}
	r.ft.advance(previewMin)
	frames(r.tt)
	if r.sounds.previewing != "" {
		t.Fatal("the accent stayed")
	}
	// A long sound keeps it longer: Chime's 1.44 s and the margin.
	r.chooseSounds("chime", "wrap")
	try()
	r.ft.advance(previewMin)
	if r.sounds.previewing == "" {
		t.Fatal("Chime's accent ended at previewMin")
	}
	r.ft.advance(1440*time.Millisecond + cueMargin - previewMin)
	if r.sounds.previewing != "" {
		t.Fatal("Chime's accent stayed")
	}
}

// TestPreviewPlayerOrder: a preview that reaches the player after a newer
// one plays nothing, and each one stops the one before.
func TestPreviewPlayerOrder(t *testing.T) {
	var plays []string
	start := func(s sounds.Target) func() {
		plays = append(plays, s.Name)
		return func() { plays = append(plays, "-"+s.Name) }
	}
	sys := func(n string) sounds.Target { return sounds.Target{Kind: sounds.KindSystem, Name: n} }
	var p previewPlayer
	p.play(2, sys("Ping"), start)
	p.play(1, sys("Pop"), start) // late
	p.play(3, sys("Frog"), start)
	p.play(4, sys("Hero"), nil) // could not start: the one before stops anyway
	p.play(5, sys("Basso"), start)
	p.play(6, sounds.Target{}, start) // None: stops the last, plays nothing
	if want := []string{"Ping", "-Ping", "Frog", "-Frog", "Basso", "-Basso"}; !slices.Equal(plays, want) {
		t.Fatalf("plays %q, want %q", plays, want)
	}
}

// TestSoundsWhileRecording: a preview during a recording leaves its
// session and its muted output alone.
func TestSoundsWhileRecording(t *testing.T) {
	r := newMuteRig(t)
	var plays []string
	r.startSound = func(s sounds.Target) func() { plays = append(plays, s.Name); return nil }
	r.feed("s1", session.Recording)
	if !r.muted() {
		t.Fatal("not muted")
	}
	r.previewSound(recordStartEvent, sounds.System("Ping"), "")
	if !r.muted() || r.sess.State != session.Recording || r.muting != "s1" || !slices.Equal(plays, []string{"Ping"}) {
		t.Fatalf("muted %v, state %s, muting %q, plays %q", r.muted(), r.sess.State, r.muting, plays)
	}
	r.feed("s1", session.Recognizing)
	if got := r.takeCues(); !slices.Equal(got, []string{"pebble:audible", "nib:audible"}) {
		t.Fatalf("cues %v", got)
	}
}
