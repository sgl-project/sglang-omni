package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The keys show once ⌘ has been down for half a second, and go as it comes
// up; a ⌘ of a shortcut shows nothing.
func TestCommandShowsCardKeys(t *testing.T) {
	a, _, _, _ := newAnswerKeyTest(t)
	down := false
	was := commandDown
	commandDown = func() bool { return down }
	t.Cleanup(func() { commandDown = was })
	openAnswerKeyCard(a, "c", "New text")
	now := time.Unix(100, 0)
	look := func(after time.Duration) bool {
		now = now.Add(after)
		a.lookCardKeys(now)
		return a.answer.ui.keys
	}
	down = true
	if look(0) || look(400*time.Millisecond) {
		t.Fatal("a short press shows the keys")
	}
	down = false
	look(50 * time.Millisecond)
	down = true
	if look(100*time.Millisecond) || look(400*time.Millisecond) || !look(100*time.Millisecond) {
		t.Fatal("the keys do not show after half a second, counted anew")
	}
	tt := cardTester(t, a)
	frames(tt)
	for _, key := range []string{"C", "M"} {
		if !hasExact(tt, key) {
			t.Errorf("no %s in %q", key, tt.Texts())
		}
	}
	down = false
	if look(10 * time.Millisecond) {
		t.Error("⌘ is up and the keys show")
	}
	if frames(tt); hasExact(tt, "M") {
		t.Errorf("the keys stay: %q", tt.Texts())
	}
}

// Return shows the main button pressed, then acts once, on the card it was
// pressed on.
func TestReturnPressesTheMainButton(t *testing.T) {
	a, _, _, _ := newAnswerKeyTest(t)
	openAnswerKeyCard(a, "c", "New text")
	a.ov.native = true // it moves
	clock := (&fakeTimers{}).install(a)
	ran := 0
	a.pressCardMain(func() { ran++ })
	a.pressCardMain(func() { ran++ })
	if !a.answer.ui.mainPressed || ran != 0 {
		t.Fatalf("pressed %v, ran %d", a.answer.ui.mainPressed, ran)
	}
	clock.advance(mainPressShows)
	if a.answer.ui.mainPressed || ran != 1 {
		t.Fatalf("after: pressed %v, ran %d", a.answer.ui.mainPressed, ran)
	}
	a.pressCardMain(func() { ran++ })
	a.answer.id = "another"
	if clock.advance(mainPressShows); ran != 1 {
		t.Error("it acts on another card")
	}
	a.answer.ui.mainPressed = false
	a.prefs.Appearance.ReduceMotion = true
	if a.pressCardMain(func() { ran++ }); ran != 2 {
		t.Error("with less motion it waits")
	}
}

// L opens the languages of a translation, and is no other card's.
func TestCardLanguageKey(t *testing.T) {
	for kind, want := range map[session.Kind]bool{store.KindTranslate: true, store.KindTranscribe: false} {
		a, fs, _, _ := newAnswerKeyTest(t)
		snap(a, session.Snapshot{ID: "c", Kind: kind, State: session.Recording})
		snap(a, session.Snapshot{ID: "c", Kind: kind, State: session.Done, Result: "New text", Card: true, Delivery: deliver.ReasonCard})
		id := configuredCardKey(fs, hotkey.CardLanguage)
		if (id != "") != want {
			t.Errorf("%s: L is bound as %q", kind, id)
		}
		if want {
			if fireAnswerKey(a, id); !a.answer.ui.langOpen {
				t.Error("L opens nothing")
			}
		}
	}
}

func configuredCardKey(fs *fakeSupervisor, want string) string {
	fs.mu.Lock()
	defer fs.mu.Unlock()
	for i := len(fs.calls) - 1; i >= 0; i-- {
		if fs.calls[i].Method != proto.MethodHotkeyConfigure {
			continue
		}
		var p proto.HotkeyConfigureParams
		json.Unmarshal(fs.calls[i].Params, &p)
		for _, b := range p.Bindings {
			if strings.HasPrefix(b.ID, want) {
				return b.ID
			}
		}
		return ""
	}
	return ""
}

// A card that opens up keeps its foot as it grows, and one that opens down
// its top; the material goes with the face.
func TestSheetFaceKeepsItsEdge(t *testing.T) {
	for _, up := range []bool{true, false} {
		now := time.Unix(0, 0)
		f := sheetFace{up: up}
		f.step(now, "s", 480, 200, false, false)
		f.step(now, "s", 480, 260, false, false)
		style := f.material(mygo.VibrancyStyle{Top: 1, Bottom: 1}, 480, 260)
		top, bottom := style.Top-1, style.Bottom-1
		if up && (top != 60 || bottom != 0) || !up && (top != 0 || bottom != 60) {
			t.Errorf("up %v: %v over it and %v under it", up, top, bottom)
		}
	}
}

// Dragged onto the centre line or against an edge, the panel is felt once.
func TestAlignmentIsFelt(t *testing.T) {
	a, _, _ := newTestApp(t)
	felt := 0
	was := alignmentTick
	alignmentTick = func() { felt++ }
	t.Cleanup(func() { alignmentTick = was })
	openAnswerKeyCard(a, "c", "New text")
	start := a.ov.frame // on the centre line
	at := func(dx int) {
		frame := start
		frame.X += dx
		a.holdVoice(frame, a.ov.area, a.ov.area)
	}
	at(60)
	at(40)
	if felt != 0 {
		t.Fatalf("felt %d times on the way", felt)
	}
	at(voiceSnap - 2)
	at(0)
	if felt != 1 {
		t.Fatalf("on the centre line: felt %d times", felt)
	}
	at(80)
	at(-start.X - 100)
	at(-start.X - 120)
	if felt != 2 {
		t.Fatalf("against the edge: felt %d times", felt)
	}
}

// A key taken lands on its button for a moment; one refused does not.
func TestRecordedKeyLands(t *testing.T) {
	a, _, _ := newTestApp(t)
	clock := (&fakeTimers{}).install(a)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+T", Trigger: settings.TriggerTap}}
	})
	id := hotkey.ID(hotkey.Note, 0)
	button := func() keyButtonViewState {
		return buildKeyButtonViewState(i18n.CurrentTranslator(), a.keyRec.keyRecording, id, "Notes", "")
	}
	a.recordKeys(id)
	a.pressKeys("Control+Option+J", true)
	if got := button(); got.Landed == 0 || got.Listening {
		t.Fatalf("taken: %+v", got)
	}
	clock.advance(landingShows)
	if got := button(); got.Landed != 0 {
		t.Fatalf("it stays: %+v", got)
	}
	a.recordKeys(id)
	if a.pressKeys("Control+Option+T", true); a.keyRec.landed != "" || a.keyRec.Refused == "" {
		t.Fatalf("a key that is Translate’s: %+v", a.keyRec.keyRecording)
	}
}

// Copy in the main window turns into a tick, and back.
func TestCopyTicksInPlace(t *testing.T) {
	copied := 0
	tt := ui.NewTester(func(c *ui.Context) {
		styled := *c.Theme()
		styleTheme(&styled, settings.Defaults().Appearance.Palette)
		c.SetTheme(&styled)
		ui.Column(c).Padding(20).Children(func() { copyIconButton(c.Key("copy"), "Copy summary", 22, 13, func() { copied++ }) })
	}, 200, 100)
	frames(tt)
	if err := tt.ClickControl("Copy summary"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if _, ok := tt.Find("Copied"); !ok || copied != 1 {
		t.Fatalf("copied %d times: %q", copied, tt.AccessLabels())
	}
	tt.Advance(copyMark + 200*time.Millisecond)
	if _, ok := tt.Find("Copy summary"); !ok {
		t.Fatalf("the tick stays: %q", tt.AccessLabels())
	}
}
