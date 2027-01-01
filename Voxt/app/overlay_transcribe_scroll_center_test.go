package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTranscribeLongResultScrollsInEveryPreviewMode drives a real transcription
// session through recording, composing and its finished result. A result with
// more than a screenful of text must scroll back to its beginning in every
// preview mode, without changing the preview's width.
func TestTranscribeLongResultScrollsInEveryPreviewMode(t *testing.T) {
	text := strings.Repeat("Meet at three tomorrow morning and bring the revised agenda with you. ", 12)
	for _, dragged := range []bool{false, true} {
		for _, liveLines := range []bool{false, true} {
			t.Run(fmt.Sprintf("dragged-%t/live-lines-%t", dragged, liveLines), func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.updateSettings(func(s *settings.Settings) {
					s.Overlay.LiveLines = liveLines
					if dragged {
						s.Features.CardFrames = map[string]settings.CardFrame{string(store.KindTranscribe): {W: 700}}
					}
				})
				shortScreen(t, a)
				s := session.Snapshot{ID: "long-transcription", Kind: store.KindTranscribe, State: session.Recording, Partial: text}
				snap(a, s)
				if dragged && a.ov.frame.Width < 700 {
					t.Fatalf("the dragged preview fixture did not take effect: %+v", a.ov.frame)
				}
				width := a.ov.frame.Width
				tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
				for _, step := range []string{"preview", "composing", "result"} {
					switch step {
					case "composing":
						s.State, s.Card, s.Draft = session.Composing, true, text
					case "result":
						s.State, s.Result, s.Delivery = session.Done, text, deliver.ReasonCard
					}
					snap(a, s)
					if a.ov.frame.Width != width {
						t.Errorf("%s changed the preview width from %d to %d", step, width, a.ov.frame.Width)
					}
					tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
					frames(tt)
					if step == "preview" {
						continue
					}
					st := &a.ov.ui.cardScroll
					if st.MaxY <= 0 {
						t.Errorf("%s does not scroll a long transcription: %+v", step, *st)
						continue
					}
					x := float32(a.ov.w/2 + layout.Pad)
					y := float32(layout.Pad + layout.CardChrome/2 + 10)
					tt.Move(x, y)
					tt.Scroll(x, y, 0, 10000)
					frames(tt)
					if st.Y <= 0 {
						t.Errorf("%s did not move to later text: %+v", step, *st)
					}
					tt.Scroll(x, y, 0, -10000)
					frames(tt)
					if st.Y != 0 {
						t.Errorf("%s cannot scroll back to the beginning: %+v", step, *st)
					}
				}
			})
		}
	}
}

// TestTranscribeWorkingTitleIsCenteredInEveryPreviewMode covers both the live
// lines face and the compact working capsule at every card size, including the
// compact face's Use transcript action. A compact title with controls is
// centered in the room left of them; without controls it is centered over the
// whole card, as is the live-lines working group.
func TestTranscribeWorkingTitleIsCenteredInEveryPreviewMode(t *testing.T) {
	for _, size := range previewSizes(store.KindTranscribe) {
		for _, liveLines := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/live-lines-%t", size.name, liveLines), func(t *testing.T) {
				a := previewSizeApp(t, store.KindTranscribe, size, liveLines)
				s := session.Snapshot{ID: "working", Kind: store.KindTranscribe, State: session.Recording, Partial: strings.Repeat("Meet at three tomorrow morning and bring the revised agenda. ", 12)}
				snap(a, s)
				s.State = session.Recognizing
				snap(a, s)
				if liveLines && a.ov.projection.view.Pill.LockedText == "" {
					t.Fatal("the long preview did not retain its words for the working state")
				}
				s.State = session.Composing
				s.CanSkip = !liveLines
				snap(a, s)
				tt := drawPreview(a)
				label := a.ov.projection.view.Pill.WorkingLabel
				r, ok := tt.Find(label)
				if !ok {
					t.Fatalf("working label %q is not visible", label)
				}
				wantCenter := float32(a.ov.frame.Width) / 2
				if !liveLines && s.CanSkip {
					skip, ok := tt.Find(i18n.T("Use transcript"))
					if !ok {
						t.Fatalf("no Use transcript beside working label %q", label)
					}
					wantCenter = (float32(layout.Pad+layout.WorkPadX) + skip.X - layout.WorkGap) / 2
				}
				delta := r.X + r.W/2 - wantCenter
				if delta < -1 || delta > 1 {
					t.Errorf("working label %q is at %+v in a %d-wide preview: center offset %.1f from %.1f", label, r, a.ov.frame.Width, delta, wantCenter)
				}
			})
		}
	}
}
