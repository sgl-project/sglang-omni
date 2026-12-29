package main

import (
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type previewSize struct {
	name  string
	sizes map[string]int
	drag  int
	want  int
}

func previewSizes(kind store.Kind) []previewSize {
	key := string(kind)
	return []previewSize{
		{name: "no-size", want: layout.LinesW},
		{name: "small", sizes: map[string]int{key: 0}, want: layout.CardSizes[0].W},
		{name: "medium", sizes: map[string]int{key: 1}, want: layout.CardSizes[1].W},
		{name: "large", sizes: map[string]int{key: 2}, want: layout.CardSizes[2].W},
		{name: "dragged", drag: 700, want: 700},
	}
}

func previewSizeApp(t *testing.T, kind store.Kind, size previewSize, liveLines bool) *app {
	t.Helper()
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Overlay.LiveLines = liveLines
		s.Features.CardSizes = size.sizes
		if size.drag > 0 {
			s.Features.CardFrames = map[string]settings.CardFrame{string(kind): {W: size.drag}}
		}
	})
	a.measureHook = nil // the view measures
	return a
}

// drawPreview draws the overlay until its measured texts have sized it.
func drawPreview(a *app) *ui.Tester {
	tt := hudTester(a.overlayView, a.ov.frame.Width, a.ov.frame.Height)
	for range 3 {
		frames(tt)
		a.overlaySync()
		tt.SetSize(a.ov.frame.Width, a.ov.frame.Height)
	}
	frames(tt)
	return tt
}

// TestSizedPreviewShowsAndScrollsItsText: a preview as wide as its feature's
// card wraps its text at that width, shows every line up to the most, then
// scrolls, and keeps its width and left edge once the recording ends.
func TestSizedPreviewShowsAndScrollsItsText(t *testing.T) {
	const sentence = "and then the meeting moves to Thursday "
	for _, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate} {
		for _, size := range previewSizes(kind) {
			t.Run(fmt.Sprintf("%s/%s", kind, size.name), func(t *testing.T) {
				a := previewSizeApp(t, kind, size, true)
				s := session.Snapshot{ID: "sized", Kind: kind, State: session.Recording}
				snap(a, s)
				x := a.ov.frame.X
				var tt *ui.Tester
				for _, count := range []int{1, 8, 12, 60} {
					s.Partial = strings.TrimSpace(strings.Repeat(sentence, count))
					snap(a, s)
					tt = drawPreview(a)
					font := a.currentSessionOverlayLayout().ReadingFont
					lines := len(wrappedLines(s.Partial, layout.LiveSize, readingWeight(font, layout.LiveWeight), font, float32(size.want-2*layout.LivePadX)))
					if want := layout.LinesHeight(float32(lines * layout.LineH)); a.ov.w != size.want || a.ov.h != want {
						t.Errorf("%d lines: %dx%d, want %dx%d", lines, a.ov.w, a.ov.h, size.want, want)
					}
					if want := float32(max(lines-layout.LinesMax, 0) * layout.LineH); a.ov.ui.lines.st.MaxY != want {
						t.Errorf("%d lines scroll by %v, want %v", lines, a.ov.ui.lines.st.MaxY, want)
					}
				}
				end := a.ov.ui.lines.st.Y
				right, middle := float32(layout.Pad+a.ov.w-layout.LivePadX-10), float32(layout.Pad+a.ov.h/2)
				tt.Move(right, middle)
				tt.Scroll(right, middle, 0, -60)
				frames(tt)
				if up := a.ov.ui.lines.st.Y; up >= end {
					t.Errorf("the wheel left the text at %v of %v", up, end)
				}
				for _, state := range []session.State{session.Recognizing, session.Composing} {
					s.State = state
					snap(a, s)
					drawPreview(a)
					if a.ov.w != size.want || a.ov.frame.X != x {
						t.Errorf("%s: %d wide at %d, want %d at %d", state, a.ov.w, a.ov.frame.X, size.want, x)
					}
				}
			})
		}
	}
}

// TestTranslatePreviewSaysItWorks: once there is nothing more to record, the
// preview that stays has the working word in its middle and no Stop.
func TestTranslatePreviewSaysItWorks(t *testing.T) {
	for _, size := range previewSizes(store.KindTranslate) {
		for _, liveLines := range []bool{false, true} {
			for _, selected := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/live-lines-%t/selected-%t", size.name, liveLines, selected), func(t *testing.T) {
					a := previewSizeApp(t, store.KindTranslate, size, liveLines)
					s := session.Snapshot{ID: "works", Kind: store.KindTranslate, State: session.Recording, Partial: "Meet at three"}
					states := []session.State{session.Recognizing, session.Composing}
					if selected {
						s.State, s.Partial, s.ReadingSelection = session.Reading, "", true
						states = states[1:]
					}
					snap(a, s)
					if tt := drawPreview(a); !tt.HasText(i18n.T("Translate")) {
						t.Errorf("%s: %q does not name the mode", s.State, tt.Texts())
					}
					if selected {
						s.Selection, s.ReadingSelection = "Meet at three", false
					}
					width := a.ov.w
					for _, state := range states {
						s.State = state
						snap(a, s)
						tt := drawPreview(a)
						r, ok := tt.Find(i18n.T("Translating"))
						if delta := r.X + r.W/2 - float32(a.ov.frame.Width)/2; !ok || delta < -1 || delta > 1 {
							t.Errorf("%s: the working word at %+v, want it centered in %d", state, r, a.ov.frame.Width)
						}
						if _, found := tt.Find(i18n.T("Stop")); found {
							t.Errorf("%s: Stop shows with nothing to stop", state)
						}
						if liveLines && !tt.HasText("Meet at three") {
							t.Errorf("%s: %q lost the text", state, tt.Texts())
						}
						if a.ov.w != width {
							t.Errorf("%s: %d wide, was %d", state, a.ov.w, width)
						}
					}
				})
			}
		}
	}
}

// TestWorkingTitleCentersWithoutBody checks the waiting title in the shared
// working capsule: with no live-text body, it is centred in the face for
// Translate, Transcribe and Rewrite, at every fixed card size.
func TestWorkingTitleCentersWithoutBody(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranslate, store.KindTranscribe, store.KindRewrite} {
		for _, size := range previewSizes(kind)[1:4] {
			for _, liveLines := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/live-lines-%t", kind, size.name, liveLines), func(t *testing.T) {
					a := previewSizeApp(t, kind, size, liveLines)
					s := session.Snapshot{ID: "works", Kind: kind, State: session.Reading, ReadingSelection: true, Selection: "Meet at three"}
					snap(a, s)
					readingX, readingWidth := a.ov.frame.X, a.ov.frame.Width
					s.State = session.Composing
					snap(a, s)
					tt := drawPreview(a)
					label := i18n.T("Rewriting")
					switch kind {
					case store.KindTranslate:
						label = i18n.T("Translating")
					case store.KindTranscribe:
						label = i18n.T("Transcribing")
					}
					r, ok := tt.Find(label)
					if !ok {
						t.Fatalf("no waiting title %q in %q", label, tt.Texts())
					}
					if dir := os.Getenv("VOXTNEW_INK"); dir != "" {
						file, err := os.Create(filepath.Join(dir, fmt.Sprintf("u024-%s-%s-liveLines=%t.png", kind, size.name, liveLines)))
						if err != nil {
							t.Fatal(err)
						}
						if err := png.Encode(file, tt.Image()); err != nil {
							file.Close()
							t.Fatal(err)
						}
						if err := file.Close(); err != nil {
							t.Fatal(err)
						}
					}
					if !liveLines {
						centre := r.Y + r.H/2
						wantCentre := float32(a.ov.frame.Height) / 2
						if centre < wantCentre-1 || centre > wantCentre+1 {
							t.Errorf("%q centre is %.2f, want %.2f (title %+v, face height %d)", label, centre, wantCentre, r, a.ov.frame.Height)
						}
					}
					if kind == store.KindTranslate && (a.ov.frame.X != readingX || a.ov.frame.Width != readingWidth) {
						t.Errorf("waiting card moved from x=%d width=%d to x=%d width=%d", readingX, readingWidth, a.ov.frame.X, a.ov.frame.Width)
					}
				})
			}
		}
	}
}

// TestRewriteBoxKeepsAPickedSize: a long answer does not widen a card whose
// size the user picked.
func TestRewriteBoxKeepsAPickedSize(t *testing.T) {
	for step := range layout.CardSizes {
		t.Run(fmt.Sprintf("size-%d", step), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.setCardSize(string(store.KindRewrite), step)
			a.box = rewriteBox{open: true, shown: true, session: "r1", area: ovTestArea}
			if got, want := a.boxFrame().Width-2*layout.Pad, layout.CardSizes[step].Width(ovTestArea, a.prefs.Overlay.Margin); got != want {
				t.Errorf("%d wide, want %d", got, want)
			}
			checkRewriteBoxGeometry(t, a)
		})
	}
}
