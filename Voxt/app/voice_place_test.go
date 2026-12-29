package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestVoicePanelHasOnePlace: the recording's bar dragged once, the
// notices, the result card and Ask all come where it is, also after a
// restart; Reset position takes it back to the settings' place.
func TestVoicePanelHasOnePlace(t *testing.T) {
	dir := testDir(t)
	var moved mygo.Rectangle
	faces := func(t *testing.T, a *app, want mygo.Rectangle) {
		t.Helper()
		check := func(what string, frame mygo.Rectangle) {
			t.Helper()
			if !sameBottom(frame, want) {
				t.Errorf("%s at %+v, want the bar's bottom at %+v", what, frame, want)
			}
		}
		snap(a, session.Snapshot{ID: "s1", State: session.Recording})
		check("the bar", a.ov.frame)
		snap(a, session.Snapshot{ID: "s1", State: session.Recognizing})
		check("the working pill", a.ov.frame)
		snap(a, session.Snapshot{})
		a.showNotice(sessionNotice{text: "Nothing to paste yet."})
		check("the notice", a.ov.frame)
		a.closeNotice()
		for _, text := range []string{"Short.", strings.Repeat("A longer answer, a few lines more. ", 12)} {
			a.answer = answerCard{open: true, kind: store.KindTranslate, text: text}
			a.overlaySync()
			check("the card", a.ov.frame)
		}
		a.answer = answerCard{}
		a.overlaySync()
		a.box.area = ovTestArea
		check("Rewrite", a.boxFrame())
	}
	t.Run("dragged", func(t *testing.T) {
		a, _, _ := newTestAppIn(t, dir)
		snap(a, session.Snapshot{ID: "s1", State: session.Recording})
		if want := layout.Frame(ovTestArea, settings.Defaults().Overlay, a.ov.w, a.ov.h); a.ov.frame != want || want.Y+want.Height != ovTestArea.Y+ovTestArea.Height-96+layout.Pad {
			t.Fatalf("a new user's bar at %+v, want %+v, 96 from the bottom", a.ov.frame, want)
		}
		if a.ov.layout.Alpha != settings.DefaultOpacity {
			t.Errorf("a new user's bar is %v opaque, want %v", a.ov.layout.Alpha, settings.DefaultOpacity)
		}
		moveVoice(a, -250, 90)
		moved = a.ov.frame
		faces(t, a, moved)

	})
	t.Run("after a restart", func(t *testing.T) {
		a, _, _ := newTestAppIn(t, dir)
		faces(t, a, moved)
		a.resetVoicePlace()
		faces(t, a, layout.Frame(ovTestArea, a.prefs.Overlay, a.ov.w, a.ov.h))
	})
}

// TestVoiceCardOpensUp: near the bottom of the screen the card opens up
// from the bar, from its first words on, and never leaves the screen.
func TestVoiceCardOpensUp(t *testing.T) {
	a, _, _ := newTestApp(t)
	snap(a, session.Snapshot{ID: "s1", State: session.Recording})
	moveVoice(a, 0, 5000)
	pill := a.ov.frame
	if pill.Y+pill.Height != ovTestArea.Y+ovTestArea.Height+layout.Pad {
		t.Fatalf("the bar let go under the screen: %+v", pill)
	}
	snap(a, session.Snapshot{})
	for _, lines := range []int{1, 4, 12, 80} {
		a.answer = answerCard{open: true, kind: store.KindTranslate, text: strings.Repeat("A longer answer, a few lines more. ", lines)}
		a.overlaySync()
		if f := a.ov.frame; f.Y+f.Height != pill.Y+pill.Height || f.Y < ovTestArea.Y || a.voiceOpensDown(ovTestArea) {
			t.Errorf("%d lines: %+v, want its foot at the bar's %+v", lines, f, pill)
		}
	}
}

// TestVoicePlaceKeepsAcrossDrags: a card dragged by its face stays exactly
// where it was let go, whichever way it opened before.
func TestVoicePlaceKeepsAcrossDrags(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, kind: store.KindTranslate, text: strings.Repeat("A longer answer, a few lines more. ", 12)}
	a.overlaySync()
	for _, y := range []int{40, 200, 420, 560, 480, 300, 120} {
		moveVoice(a, 0, y-a.ov.frame.Y)
		if a.ov.frame.Y != y {
			t.Errorf("let go at %d, the card is at %d", y, a.ov.frame.Y)
		}
	}
	centre := a.ov.frame.X
	moveVoice(a, voiceSnap-2, 0)
	if a.ov.frame.X != centre {
		t.Errorf("let go near the centre line: x %d, want %d", a.ov.frame.X, centre)
	}
	moveVoice(a, voiceSnap+20, 0)
	if a.ov.frame.X != centre+voiceSnap+20 {
		t.Errorf("let go beside the centre line: x %d", a.ov.frame.X)
	}
}

// TestVoicePlaceByScreen: the place holds in parts of the screen: after a
// change of resolution, and on a screen it was never dragged on, until it
// is dragged there.
func TestVoicePlaceByScreen(t *testing.T) {
	big := mygo.Display{Label: "Big", WorkArea: mygo.Rectangle{X: 1440, Y: 25, Width: 2560, Height: 1400}}
	small := mygo.Display{Label: "Small", WorkArea: mygo.Rectangle{Y: 25, Width: 1440, Height: 875}}
	a, _, _ := newTestApp(t)
	at := func(display mygo.Display) (float64, float64) {
		area := a.screenArea(display)
		p, _ := a.voiceAnchor(area)
		return (p.X - float64(area.X)) / float64(area.Width), (p.Y - float64(area.Y)) / float64(area.Height)
	}
	drop := func(display mygo.Display, x, y int) {
		area := a.screenArea(display)
		a.keepVoicePlace(mygo.Rectangle{X: area.X + x - layout.Pad, Y: area.Y + y - layout.Pad, Width: 200 + 2*layout.Pad, Height: layout.PillH + 2*layout.Pad}, area, false, true)
	}
	drop(big, 540, 350) // its middle a quarter across, a quarter down
	for _, display := range []mygo.Display{big, small, {Label: "Big", WorkArea: mygo.Rectangle{X: 1440, Y: 25, Width: 1920, Height: 1000}}} {
		if x, y := at(display); x != 0.25 || y != 0.25 {
			t.Errorf("on %s %v: %v, %v", display.Label, display.WorkArea, x, y)
		}
	}
	drop(small, 980, 175)
	if x, y := at(small); x != 0.75 || y != 0.2 {
		t.Errorf("dragged on the small screen: %v, %v", x, y)
	}
	if x, y := at(big); x != 0.25 || y != 0.25 {
		t.Errorf("the big screen's place moved too: %v, %v", x, y)
	}
}

// TestSettingsPlaceAfterADrag: a position picked in Settings shows at once,
// over an earlier drag.
func TestSettingsPlaceAfterADrag(t *testing.T) {
	a, _, _ := newTestApp(t)
	snap(a, session.Snapshot{ID: "s1", State: session.Recording})
	moveVoice(a, -250, 90)
	a.loadOverlayForm()
	a.settingsForm.ovStyle.margin = 60
	a.overlayEdited()
	if want := layout.Frame(ovTestArea, a.prefs.Overlay, a.ov.w, a.ov.h); a.ov.frame != want || len(a.prefs.Panel.Places) != 0 {
		t.Errorf("after the change in Settings: %+v, want %+v; places %v", a.ov.frame, want, a.prefs.Panel.Places)
	}
}

// TestLongSourceOpensWide: selected Translate streams into the card and
// reserves the wide face for the long source before the result arrives.
func TestLongSourceOpensWide(t *testing.T) {
	source := strings.Repeat("The release moves to Thursday. ", 12)
	for _, tc := range []struct {
		draft string
		wantW int
	}{{"发布", layout.CardLongW}, {strings.Repeat("发布推迟到周四。", 30), layout.CardLongW}} {
		a, _, _ := newTestApp(t)
		snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Composing, Card: true, Selection: source, Draft: tc.draft})
		if a.ov.mode != ovAnswer {
			t.Errorf("with %d characters written: %s, want the streaming answer card", len([]rune(tc.draft)), a.ov.mode)
		}
		if card := a.cachedCard(); !card.Writing || !strings.HasPrefix(tc.draft, cardTextForTest(card)) {
			t.Errorf("with %d characters written: card %q (writing %v), want the streamed draft", len([]rune(tc.draft)), cardTextForTest(card), card.Writing)
		}
		snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Done, Card: true,
			Selection: source, Result: tc.draft, Delivery: deliver.ReasonCard})
		if a.ov.mode != ovAnswer || a.ov.w != tc.wantW {
			t.Errorf("with %d characters written: %s, %d wide, want %d", len([]rune(tc.draft)), a.ov.mode, a.ov.w, tc.wantW)
		}
	}
}
