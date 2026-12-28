package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestOverlaySizeModeMatrix checks the face the overlay shows in each session
// state, for voice and selected translation, with both live-text layouts.
func TestOverlaySizeModeMatrix(t *testing.T) {
	for _, path := range []struct {
		name string
		kind store.Kind
	}{
		{name: "voice", kind: store.KindTranscribe},
		{name: "selected-translation", kind: store.KindTranslate},
	} {
		for _, liveLines := range []bool{false, true} {
			layoutName := "off"
			if liveLines {
				layoutName = "on"
			}
			for _, state := range []session.State{session.Reading, session.Recording, session.Composing, session.Done} {
				t.Run(path.name+"/"+string(state)+"/live-lines-"+layoutName, func(t *testing.T) {
					a, _, _ := newTestApp(t)
					a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
					a.sess = session.Snapshot{
						ID: "s1", Kind: path.kind, State: state,
						Selection: "A goroutine is a lightweight thread.", Partial: "Meet at three",
						Result: "Hello team.", Inserted: state == session.Done,
					}
					a.overlaySync()

					previewH := layout.PillH
					if liveLines {
						previewH = layout.LiveH
					}
					if path.name == "selected-translation" && state == session.Composing {
						if a.ov.mode != ovRecording || a.ov.h != previewH {
							t.Errorf("selected translation: %s %d×%d, want the transcription preview at %d high", a.ov.mode, a.ov.w, a.ov.h, previewH)
						}
						if a.ov.projection.view.Pill.Title != "Translating" {
							t.Errorf("selected translation title = %q, want Translating", a.ov.projection.view.Pill.Title)
						}
						return
					}

					switch state {
					case session.Reading:
						// Translate and Rewrite reserve the live-lines preview before
						// the selection arrives; the one-line layout stays compact.
						if a.ov.mode != ovRecording || a.ov.h != previewH || a.ov.w > layout.LinesW {
							t.Errorf("reading: %s %d×%d, want recording at most %d wide and %d high", a.ov.mode, a.ov.w, a.ov.h, layout.LinesW, previewH)
						}
					case session.Recording:
						if path.name == "selected-translation" {
							if a.ov.mode != ovRecording || a.ov.h != previewH {
								t.Errorf("selected translation recording: %s %d×%d, want preview height %d", a.ov.mode, a.ov.w, a.ov.h, previewH)
							}
							break
						}
						if a.ov.mode != ovRecording || a.ov.h != layout.LiveH {
							t.Errorf("recording: %s %d×%d, want recording %d high", a.ov.mode, a.ov.w, a.ov.h, layout.LiveH)
						}
						if liveLines && a.ov.w != layout.LinesW {
							t.Errorf("recording in lines: %d wide, want %d", a.ov.w, layout.LinesW)
						}
						if !liveLines && a.ov.w >= layout.LinesW {
							t.Errorf("recording on one line: %d wide, want less than %d", a.ov.w, layout.LinesW)
						}
					case session.Composing:
						if a.ov.mode != ovWorking || a.ov.h != layout.WorkH {
							t.Errorf("composing: %s %d×%d, want working %d high", a.ov.mode, a.ov.w, a.ov.h, layout.WorkH)
						}
					case session.Done:
						if a.ov.mode != ovHidden || a.ov.shown {
							t.Errorf("done: %s shown=%v, want hidden", a.ov.mode, a.ov.shown)
						}
					}
				})
			}

			t.Run(path.name+"/answer-card/live-lines-"+layoutName, func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
				a.sess = session.Snapshot{ID: "s1", Kind: path.kind, State: session.Done, Result: "Hello team."}
				a.answer = answerCard{open: true, kind: path.kind, text: "Hello team."}
				a.overlaySync()
				if a.ov.mode != ovAnswer || a.ov.w != layout.AnswerW {
					t.Errorf("answer card: %s %d wide, want answer %d wide", a.ov.mode, a.ov.w, layout.AnswerW)
				}
				if a.ov.h <= layout.CardChrome || a.ov.h >= layout.CardChrome+layout.CardBodyMax {
					t.Errorf("answer card: %d high, want its text between %d and %d", a.ov.h, layout.CardChrome, layout.CardChrome+layout.CardBodyMax)
				}
			})
		}
	}
}
