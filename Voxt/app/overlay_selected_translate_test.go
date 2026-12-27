package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestSelectedTextTranslationStaysSmallOverlay: selected-text Translate and
// Rewrite have no live ASR path. With live lines enabled Reading uses a
// compact recording bar and Composing uses the small working pill, never a
// selection preview that grows to several lines.
func TestSelectedTextTranslationStaysSmallOverlay(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranslate, store.KindRewrite} {
		for _, state := range []session.State{session.Reading, session.Composing} {
			t.Run(string(kind)+"/"+string(state), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = true })
				a.sess = session.Snapshot{ID: "s1", Kind: kind, State: state,
					Raw: "make it shorter", Selection: "A goroutine is a lightweight thread."}
				a.overlaySync()
				wantMode, wantHeight := ovWorking, layout.WorkH
				if state == session.Reading {
					wantMode, wantHeight = ovRecording, layout.PillH
				}
				if a.ov.mode != wantMode {
					t.Fatalf("mode = %s, want %s", a.ov.mode, wantMode)
				}
				t.Logf("selected overlay size = %dx%d", a.ov.w, a.ov.h)
				if a.ov.h != wantHeight {
					t.Errorf("height = %d, want compact overlay height %d", a.ov.h, wantHeight)
				}
				if a.ov.w > layout.LinesW {
					t.Errorf("width = %d, want no larger than compact recording width %d", a.ov.w, layout.LinesW)
				}
			})
		}
	}
}
