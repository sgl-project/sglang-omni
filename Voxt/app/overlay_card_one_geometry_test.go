package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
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
	for step := range 4 {
		for _, kind := range store.Kinds {
			for textName, text := range texts {
				for _, dragged := range []bool{false, true} {
					t.Run(fmt.Sprintf("size-%d/%s/%s/dragged-%t", step, kind, textName, dragged), func(t *testing.T) {
						a, _, _ := newTestApp(t)
						a.updateSettings(func(s *settings.Settings) {
							if step > 0 {
								s.Features.CardSizes = map[string]int{string(kind): step}
							}
							// The real-device profile had dragged the recording preview.
							s.Features.CardFrames = map[string]settings.CardFrame{
								recordingSizeKey: {W: 605},
							}
							if dragged {
								s.Features.CardFrames[string(kind)] = settings.CardFrame{W: 700}
							}
						})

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
						snapshot.State = session.Composing
						snapshot.Card = true
						snapshot.Draft = "A finished answer."
						record("composing")
						snapshot.State = session.Done
						snapshot.Result = snapshot.Draft
						snapshot.Delivery = deliver.ReasonCard
						record("result")

						if len(frames) == 0 {
							t.Fatal("no frames")
						}
						wantContentWidth := 605
						if step > 0 {
							wantContentWidth = layout.CardSizes[step].Width(ovTestArea, a.prefs.Overlay.Margin)
						}
						if dragged {
							wantContentWidth = 700
						}
						wantWidth := wantContentWidth + 2*layout.Pad
						first := frames[0]
						for _, frame := range frames {
							if frame.width != wantWidth {
								t.Errorf("%s used window width %d, want %d from the card's size setting; all frames: %+v", frame.step, frame.width, wantWidth, frames)
							}
							if frame.x != first.x || frame.width != first.width {
								t.Errorf("%s moved the window from x=%d width=%d to x=%d width=%d (content %d → %d); all frames: %+v",
									frame.step, first.x, first.width, frame.x, frame.width, first.contentWidth, frame.contentWidth, frames)
							}
						}
					})
				}
			}
		}
	}
}
