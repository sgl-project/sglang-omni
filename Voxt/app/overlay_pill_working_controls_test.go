package main

import (
	"fmt"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestPillWorkingControlsFitFromThePreview keeps the centered working word,
// Use transcript and Cancel from covering one another. With controls present,
// the word is centered in the room left of them. Polishing and slow work do
// not change the recording preview's width, in either language.
func TestPillWorkingControlsFitFromThePreview(t *testing.T) {
	for _, language := range []string{"en", "zh-Hans"} {
		for _, slow := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/slow-%t", language, slow), func(t *testing.T) {
				a := previewSizeApp(t, store.KindTranscribe, previewSizes(store.KindTranscribe)[0], false)
				setGeometryLanguage(language)(t, a)
				now := time.Now()
				s := session.Snapshot{ID: "working", Kind: store.KindTranscribe, State: session.Recording, StartedAt: now, Partial: "Meet at three"}
				snap(a, s)
				drawPreview(a)
				preview := a.ov.frame

				s.State, s.CanSkip, s.StoppedAt = session.Composing, true, now
				if slow {
					s.StoppedAt = now.Add(-pillSlowAfter - time.Second)
				}
				snap(a, s)
				tt := drawPreview(a)
				if a.ov.frame.X != preview.X || a.ov.frame.Width != preview.Width {
					t.Errorf("working changed the preview from %+v to %+v", preview, a.ov.frame)
				}

				label := a.ov.projection.view.Pill.WorkingLabel
				word, wordOK := tt.Find(label)
				button, buttonOK := tt.Find(i18n.T("Use transcript"))
				if !wordOK || !buttonOK {
					t.Fatalf("word=%+v (%t), button=%+v (%t)", word, wordOK, button, buttonOK)
				}
				availableLeft := float32(layout.Pad + layout.WorkPadX)
				availableRight := button.X - layout.WorkGap
				wantCenter := (availableLeft + availableRight) / 2
				if center := word.X + word.W/2; center < wantCenter-1 || center > wantCenter+1 {
					t.Errorf("word center = %.1f, want %.1f (center of the room left of the controls)", center, wantCenter)
				}
				if button.X < word.X+word.W {
					t.Errorf("button starts at %.1f but word ends at %.1f", button.X, word.X+word.W)
				}
				if slow {
					cancel, ok := tt.Find(i18n.T("Cancel"))
					if !ok {
						t.Fatal("slow working capsule has no Cancel")
					} else if cancel.X < button.X+button.W {
						t.Errorf("Cancel starts at %.1f but Use transcript ends at %.1f", cancel.X, button.X+button.W)
					}
				}
			})
		}
	}
}
