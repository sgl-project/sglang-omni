package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

var paperText = strings.Repeat("The meeting moves to Thursday at three, and the room is the big one upstairs. ", 5)

// TestLongResult: more than two lines of the small card, 280 letters or 140
// Chinese characters.
func TestLongResult(t *testing.T) {
	for text, want := range map[string]bool{
		"Short.":             false,
		"One.\nTwo.":         false,
		"One.\nTwo.\nThree.": true,
		paperText:            true,
		strings.Repeat("会议改到周四。", 5):    false,
		strings.Repeat("会议改到周四。", 21):   true,
		strings.Repeat("i ", 141):       true,
		"The meeting moves to Thursday": false,
	} {
		if got := longResult(text, ""); got != want {
			t.Errorf("%.30q: long %v", text, got)
		}
	}
}

// TestSheetFace: a long card from the pill unrolls down from the small
// card's width, never past its size, and is still once there; one line more
// makes it grow; smaller, it is at once.
func TestSheetFace(t *testing.T) {
	now := time.Unix(0, 0)
	f := sheetFace{pillFor: "s"}
	if !f.step(now, "s", 560, 400, true, false) || f.w != layout.AnswerW || f.h >= 120 {
		t.Fatalf("it opens %v×%v", f.w, f.h)
	}
	h := f.h
	for range 26 {
		now = now.Add(16 * time.Millisecond)
		f.step(now, "s", 560, 400, true, false)
		if f.h < h || f.h > 400 || f.w > 560 {
			t.Fatalf("%v×%v after %v", f.w, f.h, h)
		}
		h = f.h
	}
	now = now.Add(16 * time.Millisecond)
	if f.step(now, "s", 560, 400, true, false) || f.w != 560 || f.h != 400 {
		t.Fatalf("after 420 ms: %v×%v", f.w, f.h)
	}
	if !f.step(now, "s", 560, 424, true, false) || f.h != 400 {
		t.Fatalf("a line more: %v", f.h)
	}
	if f.step(now.Add(layout.CardGrow), "s", 560, 424, true, false) || f.h != 424 {
		t.Fatalf("a line more, then: %v", f.h)
	}
	if f.step(now.Add(time.Second), "s", 440, 100, false, false); f.w != 440 || f.h != 100 {
		t.Fatalf("smaller: %v×%v", f.w, f.h)
	}
	if f.step(now, "other", 560, 400, true, false) {
		t.Error("a card that did not come from the pill unrolls")
	}
	if g := (sheetFace{pillFor: "s"}); g.step(now, "s", 560, 400, true, true) || g.h != 400 {
		t.Error("less motion: it unrolls")
	}
}

// TestLongTranslationCard: 560 wide, at most two fifths of the screen, its
// foot faded until the end; a line about the source opens it.
func TestLongTranslationCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	source := strings.Repeat("会议改到周四下午三点，地点是楼上那间大会议室。", 6)
	snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Done, Card: true, Selection: source, TargetLanguage: "en",
		Result: strings.Repeat(paperText+"\n\n", 4)})
	card := a.cachedCard()
	if most := layout.CardLimit(ovTestArea.Height); a.ov.w != layout.CardLongW || a.ov.h != most || !a.ov.layout.CardScrolls {
		t.Fatalf("%d×%d, scrolls %v, want %d×%d", a.ov.w, a.ov.h, a.ov.layout.CardScrolls, layout.CardLongW, most)
	}
	if card.SourceLine != "From Chinese · 138 characters" {
		t.Fatalf("the source's line %q", card.SourceLine)
	}
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	for _, label := range []string{"Insert", "Copy", "Close"} {
		if r, ok := tt.Find(label); !ok || r.Y+r.H > float32(a.ov.h+layout.Pad) {
			t.Errorf("%s at %+v", label, r)
		}
	}
	click(t, tt, card.SourceLine)
	if !a.cachedCard().SourceOpen || !hasExact(tt, source) || a.ov.h != layout.CardLimit(ovTestArea.Height) {
		t.Errorf("the source does not open: %d high, %q", a.ov.h, firstTexts(tt))
	}
	click(t, tt, card.SourceLine)
	if a.cachedCard().SourceOpen {
		t.Error("the source does not fold")
	}

	// Short: the answer keeps the preview's width, with no source line.
	a.closeAnswer()
	snap(a, session.Snapshot{ID: "t2", Kind: store.KindTranslate, State: session.Recording})
	snap(a, session.Snapshot{ID: "t2", Kind: store.KindTranslate, State: session.Done, Card: true, Selection: "你好", TargetLanguage: "en", Result: "Hello."})
	if card := a.cachedCard(); a.ov.w != cardWidthForTest(a, &card) || card.SourceLine != "" || card.Long {
		t.Errorf("a short one: %d wide, %q", a.ov.w, card.SourceLine)
	}
}

// TestLongCardLinesComeIn: the lines of a long card that came from the pill
// show one after another; with less motion all at once.
func TestLongCardLinesComeIn(t *testing.T) {
	cursor := overlayCursor
	overlayCursor = func() mygo.Point { return mygo.Point{} }
	t.Cleanup(func() { overlayCursor = cursor })
	for _, still := range []bool{false, true} {
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Appearance.ReduceMotion = still })
		snap(a, session.Snapshot{ID: "t1", Kind: store.KindTranslate, State: session.Done, Card: true, Selection: "x", TargetLanguage: "en", Result: paperText})
		a.ov.ui.face.pillFor = "t1"
		view := a.overlayView
		tt := hudTester(view, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		a.ov.native = true
		tt.Frame()
		whole := hasExact(tt, strings.TrimSpace(paperText))
		if whole != still {
			t.Errorf("less motion %v: the text whole at once %v", still, whole)
		}
		tt.Advance(2 * time.Second)
		tt.Frame()
		tt.Frame()
		if !hasExact(tt, strings.TrimSpace(paperText)) {
			t.Errorf("less motion %v: after a while %q", still, firstTexts(tt))
		}
		a.ov.native = false
	}
}
