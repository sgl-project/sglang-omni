package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func boxLines(name string, n int) string {
	var lines []string
	for i := range n {
		lines = append(lines, fmt.Sprint(name, " ", i))
	}
	return strings.Join(lines, "\n")
}

func boxSay(a *app, words string) {
	snap(a, session.Snapshot{ID: "v1", Rev: a.sess.Rev + 1, Kind: store.KindRewrite, State: session.Recording, Partial: words})
}

// I1: the pictures scroll by their bar, and the text and speech do not move.
func TestBoxPicturesScrollAlone(t *testing.T) {
	a, tt := recordingBox(t)
	for i := range 12 {
		a.boxAttach(boxJPEGOf(t, 90, 60), fmt.Sprint("p", i))
	}
	fitBox(a, tt)
	first, field, said := boxFind(t, tt, "Preview p0"), boxFind(t, tt, boxField), boxFind(t, tt, "make it red")
	bar := field.X + field.W - 6
	tt.Press(bar, first.Y+4)
	tt.Move(bar, field.Y+100)
	tt.Release(bar, field.Y+100)
	frames(tt)
	if s := a.box.ui.addedScroll; s.MaxY <= 0 || s.Y < s.MaxY-1 {
		t.Errorf("the bar dragged to the foot leaves the pictures at %.0f of %.0f", s.Y, s.MaxY)
	}
	if boxFind(t, tt, boxField) != field || boxFind(t, tt, "make it red") != said {
		t.Errorf("the pictures moved the text %+v or the speech %+v", field, said)
	}
}

// I2 and I3: the text and the speech each show six whole lines, four beside
// a picture, then scroll; the caret and the newest words stay in view.
func TestBoxLongTextAndSpeechScroll(t *testing.T) {
	for _, tc := range []struct {
		pictures int
		lines    float32
	}{{0, 6}, {1, 4}} {
		t.Run(fmt.Sprint(tc.pictures, " pictures"), func(t *testing.T) {
			a, tt := recordingBox(t)
			line := boxFind(t, tt, "make it red").H
			for range tc.pictures {
				a.boxAttach(boxJPEGOf(t, 90, 60), "p")
			}
			a.box.text = boxLines("typed", 12)
			boxSay(a, boxLines("said", 12))
			fitBox(a, tt)
			field, said := boxFind(t, tt, boxField), boxFind(t, tt, boxLines("said", 12))
			if abs32(field.H-tc.lines*line) > .5 || abs32(said.H-tc.lines*line) > .5 {
				t.Errorf("the text shows %v lines, the speech %v, want %v", field.H/line, said.H/line, tc.lines)
			}
			if s := a.box.ui.heardScroll; s.MaxY <= 0 || s.Y < s.MaxY-1 {
				t.Errorf("the newest words are not in view: %v of %v", s.Y, s.MaxY)
			}
			click(t, tt, boxField)
			tt.Key(0, ui.KeyDown)
			for range 20 {
				tt.Key(0, ui.KeyDown)
			}
			tt.Type(" end")
			frames(tt)
			if s := a.box.ui.fieldScroll; !strings.Contains(a.box.text, " end") || s.MaxY <= 0 || s.Y < s.MaxY-1 {
				t.Errorf("typing at the end leaves the text at %v of %v: %q", s.Y, s.MaxY, a.box.text)
			}
			for range 20 {
				tt.Key(0, ui.KeyUp)
			}
			frames(tt)
			if y := a.box.ui.fieldScroll.Y; y != 0 {
				t.Errorf("the caret at the top leaves the text at %v", y)
			}
		})
	}
}

// I4, with everything else as well: at each size of the interface, on a large
// and a small screen, nothing leaves the window, nor the window the screen.
func TestBoxFullCardStaysInItsWindow(t *testing.T) {
	for _, area := range []mygo.Rectangle{{Width: 1920, Height: 1080}, {Width: 1280, Height: 640}} {
		for _, scale := range []float64{.9, 1, 1.25} {
			t.Run(fmt.Sprint(area.Height, " at ", scale), func(t *testing.T) {
				a, tt := recordingBox(t)
				a.prefs.Appearance.Scale, a.box.area = scale, area
				a.boxPasteText("from the clipboard\n" + boxLines("copied", 5))
				for i := range 12 {
					a.boxAttach(boxJPEGOf(t, 90, 60), fmt.Sprint("p", i))
				}
				a.box.text = boxLines("typed", 12)
				snap(a, session.Snapshot{ID: "v1", Rev: 9, Kind: store.KindRewrite, State: session.Recording, Selection: "the selected text", Partial: boxLines("said", 12)})
				fitBox(a, tt)
				s := float32(scale)
				w, h := a.boxFace()
				if window := scaledCardFrame(a.boxFrame(), scale); window.Y < area.Y-layout.Pad || window.Y+window.Height > area.Height+layout.Pad+1 {
					t.Errorf("the window %+v leaves the screen %+v", window, area)
				}
				end := float32(0)
				for _, part := range []struct {
					label string
					least float32
				}{{"Close", 20}, {"the selected text", 12}, {"Preview p0", 20}, {boxField, 14}, {boxLines("said", 12), 14}, {"Send", 28}} {
					r := boxFind(t, tt, part.label)
					if r.Y < end-1 || r.H < part.least*s-.5 || r.Y+r.H > float32(layout.Pad+h)*s || r.X+r.W > float32(layout.Pad+w)*s {
						t.Errorf("%.20q at %+v, after %v, in a face of %d by %d", part.label, r, end, w, h)
					}
					end = r.Y + r.H
				}
				if fit := a.box.ui.fit; area.Height > 1000 && fit.cut != [4]float32{} {
					t.Errorf("cut short on a large screen: %v", fit.cut)
				}
				before := h
				fitBox(a, tt)
				if _, h := a.boxFace(); h != before {
					t.Errorf("the height goes on changing: %d, then %d", before, h)
				}
			})
		}
	}
}
