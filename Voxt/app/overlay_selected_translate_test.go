package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestSelectedTextTranslationKeepsPreview: selected-text Translate keeps the
// transcription preview while it reads and works. Reading and Composing never
// fall back to the compact voice overlays.
func TestSelectedTextTranslationKeepsPreview(t *testing.T) {
	for _, liveLines := range []bool{false, true} {
		for _, state := range []session.State{session.Reading, session.Composing} {
			t.Run(string(state)+"/"+map[bool]string{false: "one-line", true: "lines"}[liveLines], func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = liveLines })
				a.sess = session.Snapshot{ID: "s1", Kind: store.KindTranslate, State: state,
					ReadingSelection: state == session.Reading, Card: state == session.Composing,
					Selection: "A goroutine is a lightweight thread managed by the Go runtime."}
				a.overlaySync()
				if a.ov.mode != ovRecording || !a.ov.shown || a.answer.open {
					t.Fatalf("mode = %s shown=%v answer=%v, want the visible transcription preview", a.ov.mode, a.ov.shown, a.answer.open)
				}
				if a.ov.h != layout.PillH {
					t.Errorf("height = %d, want preview height %d", a.ov.h, layout.PillH)
				}
				if a.ov.w > layout.LinesW {
					t.Errorf("width = %d, want no larger than preview width %d", a.ov.w, layout.LinesW)
				}
				if state == session.Composing && a.ov.projection.view.Pill.Title != "Translating" {
					t.Errorf("title = %q, want Translating", a.ov.projection.view.Pill.Title)
				}
			})
		}
	}
}

// TestSelectedTextRewriteStaysSmallOverlay: selected-text Rewrite has no live
// ASR path and keeps its compact recording and working overlays.
func TestSelectedTextRewriteStaysSmallOverlay(t *testing.T) {
	for _, state := range []session.State{session.Reading, session.Composing} {
		t.Run(string(state), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = true })
			a.sess = session.Snapshot{ID: "s1", Kind: store.KindRewrite, State: state,
				Raw: "make it shorter", Selection: "A goroutine is a lightweight thread."}
			a.overlaySync()
			wantMode, wantHeight := ovWorking, layout.WorkH
			if state == session.Reading {
				wantMode, wantHeight = ovRecording, layout.PillH
			}
			if a.ov.mode != wantMode {
				t.Fatalf("mode = %s, want %s", a.ov.mode, wantMode)
			}
			if a.ov.h != wantHeight {
				t.Errorf("height = %d, want compact overlay height %d", a.ov.h, wantHeight)
			}
			if a.ov.w > layout.LinesW {
				t.Errorf("width = %d, want no larger than compact recording width %d", a.ov.w, layout.LinesW)
			}
		})
	}
}
