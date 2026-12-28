package main

import (
	"fmt"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestResultControlsFitTheInheritedPreviewWidth checks the rendered result
// controls after a preview hands its width to the answer. A result may widen
// a too-narrow compact preview, once; it must not widen a preview whose
// controls already fit, or change the preview's left edge.
func TestResultControlsFitTheInheritedPreviewWidth(t *testing.T) {
	for _, liveLines := range []bool{false, true} {
		for _, width := range []int{layout.LinesMinW, 400, layout.AnswerW, 605} {
			for _, kind := range store.Kinds {
				for _, lang := range []string{"en", "zh-Hans"} {
					t.Run(fmt.Sprintf("live-lines-%t/width-%d/%s/%s", liveLines, width, kind, lang), func(t *testing.T) {
						a, _, _ := newTestApp(t)
						a.updateSettings(func(s *settings.Settings) {
							s.Overlay.LiveLines = liveLines
							s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: width}}
						})
						setGeometryLanguage(lang)(t, a)

						snapshot := session.Snapshot{ID: "result-controls", Kind: kind, State: session.Recording, Partial: "A short transcript."}
						if kind == store.KindRewrite {
							snapshot.Raw = "make it shorter"
						}
						snap(a, snapshot)
						preview := a.ov.frame
						previewWidth := a.ov.w

						snapshot.State = session.Done
						snapshot.Card = true
						snapshot.Result = "A result."
						snapshot.Delivery = deliver.ReasonCard
						if kind == store.KindTranslate {
							snapshot.TargetLanguage = "zh-Hant" // the widest language name
						}
						snap(a, snapshot)
						if a.ov.mode != ovAnswer {
							t.Fatalf("result mode = %v, want %v", a.ov.mode, ovAnswer)
						}
						if a.ov.frame.X != preview.X {
							t.Errorf("result left edge moved from %d to %d", preview.X, a.ov.frame.X)
						}
						if a.ov.w < previewWidth {
							t.Errorf("result width %d is narrower than the inherited preview width %d", a.ov.w, previewWidth)
						}

						renderOverlay(t, a)
						a.overlayRestyle() // use the controls' measured text widths
						tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
						frames(tt)
						actions := []string{"Insert", "Copy", "More"}
						if kind == store.KindTranslate {
							actions = []string{"Insert", "Translate into", "Copy", "Ask about this", "More"}
						} else if kind == store.KindRewrite {
							actions = []string{"Insert", "Copy", "Ask about this", "More"}
						}
						right := float32(layout.Pad + a.ov.w - layout.CardPadX)
						previousRight := float32(-1)
						fits := true
						for _, label := range actions {
							r, ok := tt.Find(i18n.T(label))
							if !ok {
								t.Errorf("no %q control in %q", i18n.T(label), firstTexts(tt))
								fits = false
								continue
							}
							t.Logf("%q control at %+v", label, r)
							if r.X < previousRight-0.5 {
								t.Errorf("%q at %+v overlaps the preceding control ending at %v", label, r, previousRight)
								fits = false
							}
							if r.X+r.W > right+0.5 {
								t.Errorf("%q at %+v is clipped by the card's content edge %v", label, r, right)
								fits = false
							}
							previousRight = r.X + r.W
						}
						close, ok := tt.Find(i18n.T("Close"))
						if !ok {
							t.Error("no Close control")
							fits = false
						} else {
							t.Logf("Close control at %+v", close)
							if close.X+close.W > float32(layout.Pad+a.ov.w-6)+0.5 {
								t.Errorf("Close at %+v is clipped by the card's edge", close)
								fits = false
							}
						}
						if fits && a.ov.w > previewWidth && float32(a.ov.w) > previousRight+0.5 {
							t.Errorf("result width = %d although the controls only reach %v and the inherited preview is %d wide", a.ov.w, previousRight, previewWidth)
						}
					})
				}
			}
		}
	}
}

// TestResultWidthDoesNotFollowStreamingText extends the one-width matrix to
// the composing frame and a longer streaming draft. The first result frame is
// the only one allowed to widen a narrow compact preview.
func TestResultWidthDoesNotFollowStreamingText(t *testing.T) {
	for _, kind := range store.Kinds {
		for _, liveLines := range []bool{false, true} {
			for _, lang := range []string{"en", "zh-Hans"} {
				t.Run(fmt.Sprintf("%s/live-lines-%t/%s", kind, liveLines, lang), func(t *testing.T) {
					a, _, _ := newTestApp(t)
					a.updateSettings(func(s *settings.Settings) {
						s.Overlay.LiveLines = liveLines
						s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: layout.LinesMinW}}
					})
					setGeometryLanguage(lang)(t, a)
					snapshot := session.Snapshot{ID: "stream-width", Kind: kind, State: session.Recording, Partial: "A short transcript."}
					if kind == store.KindRewrite {
						snapshot.Raw = "make it shorter"
					}
					snap(a, snapshot)
					previewX, previewWidth := a.ov.frame.X, a.ov.w

					snapshot.State = session.Composing
					snapshot.Card = true
					snapshot.Draft = "The first streamed draft."
					snap(a, snapshot)
					if a.ov.mode != ovAnswer {
						t.Fatalf("composing mode = %v, want %v", a.ov.mode, ovAnswer)
					}
					composingX, composingWidth := a.ov.frame.X, a.ov.w
					if composingX != previewX {
						t.Errorf("first result frame moved from x=%d to x=%d", previewX, composingX)
					}
					if liveLines && composingWidth != previewWidth {
						t.Errorf("live-lines result width changed from %d to %d", previewWidth, composingWidth)
					}
					if composingWidth < previewWidth {
						t.Errorf("result width %d is narrower than preview width %d", composingWidth, previewWidth)
					}

					snapshot.Draft = "A much longer streamed draft that must not resize the result card after it appeared. 中文内容也会继续增长。"
					snap(a, snapshot)
					if a.ov.frame.X != composingX || a.ov.w != composingWidth {
						t.Errorf("streaming changed composing geometry from x=%d width=%d to x=%d width=%d", composingX, composingWidth, a.ov.frame.X, a.ov.w)
					}
					snapshot.State = session.Done
					snapshot.Result = snapshot.Draft
					snapshot.Delivery = deliver.ReasonCard
					if kind == store.KindTranslate {
						snapshot.TargetLanguage = "zh-Hant"
					}
					snap(a, snapshot)
					if a.ov.frame.X != composingX {
						t.Errorf("finishing moved the result from x=%d to x=%d", composingX, a.ov.frame.X)
					}
					if a.ov.w < composingWidth {
						t.Errorf("finishing shrank the result from %d to %d", composingWidth, a.ov.w)
					}
					if liveLines && a.ov.w != previewWidth {
						t.Errorf("live-lines result width changed from %d to %d", previewWidth, a.ov.w)
					}
				})
			}
		}
	}
}
