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
// fall back to the compact voice overlays. The selection arrives after the
// shortcut, so reading it must not resize the live-lines preview.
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
				previewH := layout.PillH
				if liveLines {
					previewH = layout.LiveH
				}
				if a.ov.h != previewH {
					t.Errorf("height = %d, want preview height %d", a.ov.h, previewH)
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

// TestSelectedTextRewriteKeepsPreview: selected-text Rewrite uses the same
// transcription preview as Translate instead of opening a small working pill.
func TestSelectedTextRewriteKeepsPreview(t *testing.T) {
	for _, state := range []session.State{session.Reading, session.Composing} {
		t.Run(string(state), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = true })
			a.sess = session.Snapshot{ID: "s1", Kind: store.KindRewrite, State: state,
				Raw: "make it shorter", Selection: "A goroutine is a lightweight thread."}
			a.overlaySync()
			if a.ov.mode != ovRecording {
				t.Fatalf("mode = %s, want %s", a.ov.mode, ovRecording)
			}
			if a.ov.h != layout.LiveH {
				t.Errorf("height = %d, want preview height %d", a.ov.h, layout.LiveH)
			}
			if a.ov.w > layout.LinesW {
				t.Errorf("width = %d, want no larger than preview width %d", a.ov.w, layout.LinesW)
			}
			if state == session.Composing && a.ov.projection.view.Pill.Title != "Rewriting" {
				t.Errorf("title = %q, want Rewriting", a.ov.projection.view.Pill.Title)
			}
		})
	}
}
