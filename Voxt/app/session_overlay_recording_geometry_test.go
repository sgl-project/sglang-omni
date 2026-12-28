package main

import (
	"fmt"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type recordingGeometryFrame struct {
	step       string
	mode       overlayMode
	x, y, w, h int
	shown      bool
}

// TestRecordingPreviewGeometrySequence follows the shortcut's real event order:
// Selection is empty while Reading, then arrives, then the model composes and
// returns a result. Every kind keeps the transcription preview's width and left
// edge when the answer card opens. Translate and Rewrite keep one stable
// transcription preview before the first words, then stream into the answer card.
func TestRecordingPreviewGeometrySequence(t *testing.T) {
	for _, recordingWidth := range []int{0, layout.LinesMinW} {
		for _, kind := range store.Kinds {
			for _, selected := range []bool{false, true} {
				for _, liveLines := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/selection-%t/live-lines-%t/recording-%d", kind, selected, liveLines, recordingWidth), func(t *testing.T) {
						a, _, _ := newTestApp(t)
						a.updateSettings(func(s *settings.Settings) {
							s.Overlay.LiveLines = liveLines
							if recordingWidth > 0 {
								s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: recordingWidth}}
							}
						})
						snapshot := session.Snapshot{ID: "preview", Kind: kind, State: session.Reading}
						if kind == store.KindTranscribe {
							snapshot.State = session.Recording
						}
						if selected {
							snapshot.Selection = "A goroutine is a lightweight thread."
						}
						if kind == store.KindRewrite {
							snapshot.Raw = "make it shorter"
						}
						var sequence []recordingGeometryFrame
						record := func(step string) {
							t.Helper()
							snap(a, snapshot)
							frame := recordingGeometryFrame{
								step: step, mode: a.ov.mode, x: a.ov.frame.X, y: a.ov.frame.Y,
								w: a.ov.w, h: a.ov.h, shown: a.ov.shown,
							}
							sequence = append(sequence, frame)
							t.Logf("%-15s %-9s content=%dx%d shown=%v", step, frame.mode, frame.w, frame.h, frame.shown)
						}

						record("pressed")
						if selected {
							// The selection is read after the shortcut, not before it.
							snapshot.ReadingSelection = true
							record("selection-read")
						} else {
							snapshot.State = session.Recording
							snapshot.Partial = "Meet"
							record("first-words")
						}
						snapshot.State = session.Composing
						snapshot.Card = true
						snapshot.ReadingSelection = false
						snapshot.Draft = "Translated text."
						record("composing")
						snapshot.State = session.Done
						snapshot.Result = snapshot.Draft
						snapshot.Delivery = deliver.ReasonCard
						record("result")

						wantHeight := layout.PillH
						if liveLines {
							wantHeight = layout.LiveH
						}
						for _, frame := range sequence {
							if !frame.shown {
								t.Errorf("%s: overlay closed instead of changing in place: %+v", frame.step, sequence)
							}
							if frame.step == "result" {
								continue
							}
							if kind != store.KindTranscribe {
								if frame.step == "composing" {
									if frame.mode != ovAnswer {
										t.Errorf("%s: mode=%s, want the streaming answer card", frame.step, frame.mode)
									}
									continue
								}
								if frame.mode != ovRecording {
									t.Errorf("%s: mode=%s, want the recording transcription preview", frame.step, frame.mode)
								}
								if frame.mode == ovWorking || frame.h == layout.WorkH {
									t.Errorf("%s: small working overlay appeared: %+v", frame.step, frame)
								}
								if frame.h != wantHeight {
									t.Errorf("%s: preview height=%d, want %d: %+v", frame.step, frame.h, wantHeight, sequence)
								}
								first := sequence[0]
								if frame.w != first.w || frame.h != first.h {
									t.Errorf("%s: preview resized from %+v to %+v", frame.step, first, frame)
								}
							}
						}
						result := sequence[len(sequence)-1]
						if result.mode != ovAnswer || !a.answer.open {
							t.Errorf("result did not open the answer card in place: %+v", result)
						}
						if (kind != store.KindTranscribe || recordingWidth > 0) && liveLines { // a pill can be narrower than a card
							previewIndex := 0
							for i, frame := range sequence[:len(sequence)-1] {
								if frame.mode == ovRecording {
									previewIndex = i
								}
							}
							preview := sequence[previewIndex]
							wantWidth := preview.w
							if recordingWidth > 0 {
								wantWidth = max(wantWidth, layout.AnswerW)
							}
							for _, frame := range sequence[previewIndex+1:] {
								if frame.w != wantWidth || frame.x != preview.x {
									t.Errorf("%s changed the preview width or left edge (want width %d): preview=%+v frame=%+v", frame.step, wantWidth, preview, frame)
								}
							}
						}
					})
				}
			}
		}
	}
}
