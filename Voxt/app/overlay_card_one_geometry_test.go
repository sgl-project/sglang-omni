package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type oneGeometryFrame struct {
	step         string
	x, width     int
	contentWidth int
}

// TestCardGeometryHasOneWidthSource drives the real session states for every
// card size and text length. A card's left and right window edges stay fixed
// from its preview or waiting state through its result.
func TestCardGeometryHasOneWidthSource(t *testing.T) {
	texts := map[string]string{
		"short": "A goroutine is a lightweight thread.",
		"wrap":  strings.Repeat("A goroutine is a lightweight thread managed by the Go runtime. ", 3),
		"long":  strings.Repeat("A goroutine is a lightweight thread managed by the Go runtime. ", 12),
	}
	for _, savedRecording := range []bool{false, true} {
		for step := range 4 {
			for _, kind := range store.Kinds {
				for textName, text := range texts {
					for _, dragged := range []bool{false, true} {
						for _, liveLines := range []bool{false, true} {
							t.Run(fmt.Sprintf("saved-recording-%t/size-%d/%s/%s/dragged-%t/live-lines-%t", savedRecording, step, kind, textName, dragged, liveLines), func(t *testing.T) {
								a, _, _ := newTestApp(t)
								a.updateSettings(func(s *settings.Settings) {
									s.Overlay.LiveLines = liveLines
									if step > 0 {
										s.Features.CardSizes = map[string]int{string(kind): step}
									}
									if savedRecording {
										// The dragged profile keeps the recording preview's saved width.
										s.Features.CardFrames = map[string]settings.CardFrame{
											recordingSizeKey: {W: 605},
										}
									}
									if dragged {
										if s.Features.CardFrames == nil {
											s.Features.CardFrames = map[string]settings.CardFrame{}
										}
										s.Features.CardFrames[string(kind)] = settings.CardFrame{W: 700}
									}
								})
								if !savedRecording && step == 0 && !dragged {
									// A never-dragged case must not inherit a width from its fixture.
									if len(a.prefs.Features.CardFrames) != 0 || len(a.prefs.Features.CardSizes) != 0 {
										t.Fatalf("never-dragged profile has stored widths: frames=%v sizes=%v", a.prefs.Features.CardFrames, a.prefs.Features.CardSizes)
									}
								}

								snapshot := session.Snapshot{ID: "geometry", Kind: kind, State: session.Reading, Selection: "A goroutine is a lightweight thread."}
								if kind == store.KindTranscribe {
									snapshot.State = session.Recording
								}
								if kind == store.KindRewrite {
									snapshot.Raw = "make it shorter"
								}
								var frames []oneGeometryFrame
								record := func(step string) {
									t.Helper()
									snap(a, snapshot)
									frames = append(frames, oneGeometryFrame{step: step, x: a.ov.frame.X, width: a.ov.frame.Width, contentWidth: a.ov.w})
								}

								if kind == store.KindTranscribe {
									snapshot.Partial = text
									record("preview")
								} else {
									record("waiting")
									snapshot.State = session.Recording
									snapshot.Partial = text
									record("preview")
								}
								snapshot.State = session.Recognizing
								record("working")
								snapshot.State = session.Composing
								snapshot.Card = true
								snapshot.Draft = text
								record("composing")
								snapshot.State = session.Done
								snapshot.Result = snapshot.Draft
								snapshot.Delivery = deliver.ReasonCard
								record("result")

								if len(frames) == 0 {
									t.Fatal("no frames")
								}
								wantContentWidth := layout.LinesW
								if savedRecording {
									wantContentWidth = 605
								}
								if step > 0 {
									wantContentWidth = layout.CardSizes[step].Width(ovTestArea, a.prefs.Overlay.Margin)
								}
								if dragged {
									wantContentWidth = 700
								}
								wantWidth := wantContentWidth + 2*layout.Pad
								first := frames[0]
								answerStart := -1
								for i, frame := range frames {
									if frame.step == "result" {
										answerStart = i
										break
									}
								}
								// A one-line preview without a saved recording frame has its
								// own content-driven width; it still has to keep that width
								// through the answer instead of resizing to the card default.
								checkConfiguredWidth := liveLines || step > 0 || dragged
								for i, frame := range frames {
									if answerStart >= 0 && i >= answerStart {
										// The result may widen a too-narrow compact preview only
										// in its first frame. Once streaming or finishing, its width
										// and left edge stay fixed.
										firstAnswer := frames[answerStart]
										if frame.x != first.x || frame.width != firstAnswer.width {
											t.Errorf("%s resized a started result from x=%d width=%d to x=%d width=%d; all frames: %+v",
												frame.step, first.x, firstAnswer.width, frame.x, frame.width, frames)
										}
										continue
									}
									if checkConfiguredWidth && frame.width != wantWidth {
										t.Errorf("%s used window width %d, want %d from the card's size setting; all frames: %+v", frame.step, frame.width, wantWidth, frames)
									}
									if frame.x != first.x || frame.width != first.width {
										t.Errorf("%s moved the window from x=%d width=%d to x=%d width=%d (content %d → %d); all frames: %+v",
											frame.step, first.x, first.width, frame.x, frame.width, first.contentWidth, frame.contentWidth, frames)
									}
								}
								if answerStart > 0 {
									firstAnswer := frames[answerStart]
									if liveLines && firstAnswer.width != first.width {
										t.Errorf("live-lines result changed width from %d to %d", first.width, firstAnswer.width)
									}
									if firstAnswer.width < first.width {
										t.Errorf("result shrank from %d to %d", first.width, firstAnswer.width)
									}
								}
							})
						}
					}
				}
			}
		}
	}
}

// TestRewriteBoxUsesOneWidthSource covers the real Rewrite window, which is
// not the session overlay used by the matrix above. With no Rewrite size or
// drag of its own, it must use the recording preview's saved width (605), or
// its never-dragged live-lines width (layout.LinesW), just like the Transcribe
// and Translate answers.
func TestRewriteBoxUsesOneWidthSource(t *testing.T) {
	for _, test := range []struct {
		name      string
		step      int
		recording int
		dragged   int
		want      int
	}{
		{name: "default-uses-recording-width", recording: 605, want: 605},
		{name: "large-uses-card-size", step: 2, recording: 605, want: 760},
		{name: "never-dragged-uses-recording-default", want: layout.LinesW},
		{name: "explicit-drag-still-wins", recording: 605, dragged: 440, want: 440},
	} {
		for _, liveLines := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/live-lines-%t", test.name, liveLines), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) {
					s.Overlay.LiveLines = liveLines
					if test.step > 0 {
						s.Features.CardSizes = map[string]int{string(store.KindRewrite): test.step}
					}
					if test.recording > 0 {
						s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: test.recording}}
					}
					if test.dragged > 0 {
						s.Features.CardFrames[string(store.KindRewrite)] = settings.CardFrame{W: test.dragged}
					}
				})
				a.box = rewriteBox{open: true, shown: true, area: ovTestArea}
				w, _ := a.boxFace()
				if w != test.want {
					t.Errorf("Rewrite box content width = %d, want %d; window = %+v", w, test.want, a.boxFrame())
				}
				if got := a.boxFrame().Width; got != test.want+2*layout.Pad {
					t.Errorf("Rewrite box window width = %d, want %d", got, test.want+2*layout.Pad)
				}
			})
		}
	}
}

func TestRewriteBoxKeepsItsWidthWhileALongAnswerArrives(t *testing.T) {
	for _, liveLines := range []bool{false, true} {
		t.Run(fmt.Sprintf("live-lines-%t", liveLines), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
			a.box = rewriteBox{open: true, shown: true, session: "r1", area: ovTestArea}
			checkRewriteBoxGeometry(t, a)
		})
	}
}

// TestRewriteBoxWidthInputs applies each remaining width or left-edge input
// to the same real state sequence, with no saved size or drag.
func TestRewriteBoxWidthInputs(t *testing.T) {
	for _, test := range []struct {
		name      string
		area      mygo.Rectangle
		configure func(*testing.T, *app)
	}{
		{name: "display-narrow", area: mygo.Rectangle{Width: 1024, Height: 700}},
		{name: "display-wide", area: mygo.Rectangle{Width: 2560, Height: 1415}},
		{name: "display-second", area: mygo.Rectangle{X: 2560, Y: 25, Width: 1440, Height: 875}},
		{name: "margin-zero", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.Margin = 0 })
		}},
		{name: "margin-32", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.Margin = 32 })
		}},
		{name: "font-sans", configure: setGeometryFont(settings.FontDefault)},
		{name: "font-serif", configure: setGeometryFont(settings.FontSerif)},
		{name: "font-mono", configure: setGeometryFont(settings.FontMono)},
		{name: "language-english", configure: setGeometryLanguage("en")},
		{name: "language-chinese", configure: setGeometryLanguage("zh-Hans")},
		{name: "hide-live-text", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.HideLiveText = true })
		}},
		{name: "show-time", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.ShowTime = true })
		}},
		{name: "position-top", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.Position = "top" })
		}},
		{name: "align-left", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.Align = settings.AlignLeft })
		}},
		{name: "sessions-on", configure: func(_ *testing.T, a *app) {
			a.updateSettings(func(s *settings.Settings) { s.Features.SessionsOn = true })
		}},
	} {
		for _, liveLines := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/live-lines-%t", test.name, liveLines), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
				area := ovTestArea
				if test.area.Width > 0 {
					area = test.area
				}
				a.ov.area = area
				a.box = rewriteBox{open: true, shown: true, session: "r1", area: area}
				if test.configure != nil {
					test.configure(t, a)
				}
				if len(a.prefs.Features.CardFrames) != 0 || len(a.prefs.Features.CardSizes) != 0 {
					t.Fatalf("no-preset case inherited widths: frames=%v sizes=%v", a.prefs.Features.CardFrames, a.prefs.Features.CardSizes)
				}
				checkRewriteBoxGeometry(t, a)
			})
		}
	}
}

func setGeometryFont(font string) func(*testing.T, *app) {
	return func(_ *testing.T, a *app) {
		a.updateSettings(func(s *settings.Settings) { s.Appearance.Font = font })
	}
}

func setGeometryLanguage(language string) func(*testing.T, *app) {
	return func(t *testing.T, a *app) {
		previous := i18n.Locale()
		t.Cleanup(func() { i18n.SetLocale(previous) })
		a.updateSettings(func(s *settings.Settings) { s.General.Language = language })
		i18n.SetLocale(language)
	}
}

func checkRewriteBoxGeometry(t *testing.T, a *app) {
	t.Helper()
	line := "A goroutine is a lightweight thread managed by the Go runtime. "
	want := a.boxFrame()
	for _, s := range []session.Snapshot{
		{State: session.Recording, Partial: "make it longer"},
		{State: session.Composing, Spoken: "make it longer", Draft: line},
		{State: session.Composing, Spoken: "make it longer", Draft: strings.Repeat(line, 6)},
		{State: session.Done, Spoken: "make it longer", Result: strings.Repeat(line, 6), Delivery: deliver.ReasonCard},
	} {
		s.ID, s.Kind, s.Card = "r1", store.KindRewrite, true
		snap(a, s)
		a.boxSync()
		if got := a.boxFrame(); got.X != want.X || got.Width != want.Width {
			t.Errorf("%s: x=%d width=%d, want x=%d width=%d", s.State, got.X, got.Width, want.X, want.Width)
		}
	}
}
