package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTabKeepsTheBarsWidth: Tab switches a recording between Transcribe,
// Translate and Rewrite. The bar keeps its width and place, whatever widths
// an older settings file holds, and so does the Rewrite card.
func TestTabKeepsTheBarsWidth(t *testing.T) {
	const transcribe, translate, rewrite = string(store.KindTranscribe), string(store.KindTranslate), string(store.KindRewrite)
	for _, test := range []struct {
		name  string
		saved map[string]settings.CardFrame
		want  int
	}{
		{"never dragged", nil, 508},
		{"transcribe wider", map[string]settings.CardFrame{transcribe: {W: 720, H: 300}, recordingSizeKey: {W: 600, H: 200}}, 720},
		{"translate wider", map[string]settings.CardFrame{translate: {W: 720}, recordingSizeKey: {W: 600}}, 600},
		{"only rewrite", map[string]settings.CardFrame{rewrite: {W: 640}}, 640},
		{"narrower than a card", map[string]settings.CardFrame{recordingSizeKey: {W: 340, H: 200}}, 440},
	} {
		for _, language := range []string{"en", "zh-Hans"} {
			t.Run(fmt.Sprintf("%s/%s", test.name, language), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				setGeometryLanguage(language)(t, a)
				a.updateSettings(func(s *settings.Settings) { s.Features.CardFrames = test.saved })
				x := 0
				for i, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite, store.KindTranscribe} {
					// Its own session each time, so no width is remembered.
					snap(a, session.Snapshot{ID: fmt.Sprint(i), Kind: kind, State: session.Recording, Switchable: true, Partial: "Meet at three"})
					if i == 0 {
						x = a.ov.frame.X
					}
					if a.ov.w != test.want || a.ov.frame.X != x {
						t.Errorf("%s: %d wide at %d, want %d at %d", kind, a.ov.w, a.ov.frame.X, test.want, x)
					}
				}
				a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
				if w, _ := a.boxFace(); w != test.want {
					t.Errorf("the Rewrite card is %d wide, want %d", w, test.want)
				}
			})
		}
	}
}

// TestADragSetsOneWidth: a drag of any of the bars and cards sets the width of
// all, and each keeps its own height.
func TestADragSetsOneWidth(t *testing.T) {
	for _, dragged := range voiceSizeKeys {
		t.Run(dragged, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			saved := map[string]settings.CardFrame{}
			for i, key := range voiceSizeKeys {
				saved[key] = settings.CardFrame{W: 500 + 10*i, H: 200 + 10*i}
			}
			a.updateSettings(func(s *settings.Settings) { s.Features.CardFrames = saved })
			a.setCardFrame(dragged, settings.CardFrame{W: 700, H: 333})
			for i, key := range voiceSizeKeys {
				want := settings.CardFrame{W: 700, H: 200 + 10*i}
				if key == dragged {
					want.H = 333
				}
				if got := a.cardFrame(key); got != want || a.prefs.Features.CardFrames[key] != want {
					t.Errorf("%s: %v, want %v", key, got, want)
				}
			}
			a.saveCardFrame(dragged, settings.CardFrame{W: 900, H: 400}, false)
			if got, want := a.cardFrame(dragged), (settings.CardFrame{W: 700, H: 400}); got != want {
				t.Errorf("a drag of the height: %v, want %v", got, want)
			}
		})
	}
}

// TestTabToAPickedSize: a size picked in Settings stays the feature's own,
// also when Tab reaches it within one session and after a drag of the bar.
func TestTabToAPickedSize(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.CardSizes = map[string]int{string(store.KindRewrite): 2}
		s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: 605}}
	})
	check := func(transcribe, rewrite int) {
		t.Helper()
		for _, kind := range []store.Kind{store.KindTranscribe, store.KindRewrite, store.KindTranslate} {
			want := transcribe
			if kind == store.KindRewrite {
				want = rewrite
			}
			snap(a, session.Snapshot{ID: "one", Kind: kind, StartKind: store.KindTranscribe, State: session.Recording, Switchable: true, Partial: "Meet at three"})
			if a.ov.w != want {
				t.Errorf("%s is %d wide, want %d", kind, a.ov.w, want)
			}
		}
	}
	check(605, 760)
	snap(a, session.Snapshot{ID: "one", Kind: store.KindRewrite, State: session.Recording, Switchable: true, Partial: "Meet at three"})
	a.setCardFrame(recordingSizeKey, settings.CardFrame{W: 820})
	check(605, 820) // the bar was Rewrite's when it was dragged
	snap(a, session.Snapshot{ID: "one", Kind: store.KindTranscribe, State: session.Recording, Switchable: true, Partial: "Meet at three"})
	a.setCardFrame(recordingSizeKey, settings.CardFrame{W: 640})
	check(640, 820)
}

// TestBarHeightDrag: a drag of the bar's height saves no width, and the live
// preview keeps that height. With a size picked in Settings, and in the bar
// without lines, the preview stays as it was.
func TestBarHeightDrag(t *testing.T) {
	for _, test := range []struct {
		name                       string
		lines, picked              bool
		width, before, held, after int
	}{
		{"lines", true, false, 508, 216, 156, 156},
		{"lines, picked size", true, true, 760, 216, 216, 216},
		{"one line", false, false, 303, 76, 76, 76},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) {
				s.Overlay.LiveLines = test.lines
				if test.picked {
					s.Features.CardSizes = map[string]int{string(store.KindTranscribe): 2}
				}
			})
			text := "Hi"
			if test.lines {
				text = strings.Repeat("Meet at three and bring the slides. ", 40)
			}
			s := session.Snapshot{ID: "one", Kind: store.KindTranscribe, State: session.Recording, Switchable: true, Partial: text}
			check := func(when string, h int) {
				t.Helper()
				if a.ov.w != test.width || a.ov.h != h {
					t.Errorf("%s: %dx%d, want %dx%d", when, a.ov.w, a.ov.h, test.width, h)
				}
			}
			snap(a, s)
			check("before", test.before)
			a.resizeCard(cardEdgeBottom, 0, -60)
			check("held", test.held)
			a.endCardResize()
			check("let go", test.after)
			s.ID = "two"
			snap(a, s)
			check("the next recording", test.after)
			if got := a.prefs.Features.CardFrames[recordingSizeKey]; got.W != 0 || got.H == 0 {
				t.Errorf("saved %+v, want a height only", got)
			}
		})
	}
}

// TestClickOnAnEdgeResizesNothing: pressing an edge without moving neither
// changes the bar nor saves a size.
func TestClickOnAnEdgeResizesNothing(t *testing.T) {
	for _, lines := range []bool{true, false} {
		for _, edge := range []uint8{cardEdgeLeft, cardEdgeRight, cardEdgeTop, cardEdgeBottom} {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = lines })
			snap(a, session.Snapshot{ID: "one", Kind: store.KindTranscribe, State: session.Recording, Switchable: true, Partial: "Hi"})
			w, h := a.ov.w, a.ov.h
			for range 3 {
				a.resizeCard(edge, 0, 0)
			}
			if a.ov.w != w || a.ov.h != h {
				t.Errorf("held: %dx%d, want %dx%d", a.ov.w, a.ov.h, w, h)
			}
			a.endCardResize()
			if frames := a.prefs.Features.CardFrames; a.ov.w != w || a.ov.h != h || len(frames) != 0 {
				t.Errorf("let go: %dx%d, saved %v, want %dx%d and nothing", a.ov.w, a.ov.h, frames, w, h)
			}
		}
	}
}

// TestTaskDragLeavesTheVoiceWidth: the task panel's width is its own.
func TestTaskDragLeavesTheVoiceWidth(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: 605}, string(store.KindRewrite): {W: 605, H: 300}}
	})
	a.setCardFrame("task", settings.CardFrame{W: 900, H: 500})
	frames := a.prefs.Features.CardFrames
	if frames["task"].W != 900 || frames[recordingSizeKey].W != 605 || frames[string(store.KindRewrite)] != (settings.CardFrame{W: 605, H: 300}) {
		t.Errorf("saved %v", frames)
	}
}

// TestWidthDragKeepsTheHeight: a drag of the width leaves the live preview as
// high as its text, also with a size picked in Settings.
func TestWidthDragKeepsTheHeight(t *testing.T) {
	for _, size := range []string{"default", "picked", "dragged"} {
		for _, sentences := range []int{1, 5, 40} {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) {
				s.Overlay.LiveLines = true
				switch size {
				case "picked":
					s.Features.CardSizes = map[string]int{string(store.KindTranscribe): 2}
				case "dragged":
					s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: 600, H: 180}}
				}
			})
			text := strings.Repeat("Meet at three and bring the slides. ", sentences)
			snap(a, session.Snapshot{ID: "one", Kind: store.KindTranscribe, State: session.Recording, Switchable: true, Partial: text})
			width, height := a.ov.w, a.ov.h
			for i := range 3 {
				a.resizeCard(cardEdgeRight, 15, 0)
				if a.ov.w != width+15*(i+1) || a.ov.h != height {
					t.Errorf("size %s, %d sentences, drag %d: %dx%d, want %dx%d", size, sentences, i+1, a.ov.w, a.ov.h, width+15*(i+1), height)
				}
			}
			a.endCardResize()
			if a.ov.h != height {
				t.Errorf("size %s, %d sentences, let go: %d high, want %d", size, sentences, a.ov.h, height)
			}
		}
	}
}
