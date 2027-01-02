package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// driveCardLeftEdge puts each card's real frame function at the same geometry:
// a 476-wide preview, then a 596-wide result.
func driveCardLeftEdge(t *testing.T, a *app, kind store.Kind, resultWidth int) (preview, result mygo.Rectangle) {
	t.Helper()
	const previewWidth = 476
	a.ov.area = ovTestArea
	a.prefs.Overlay.LiveLines = false
	a.ov.shown = true
	a.ov.mode = ovRecording
	a.ov.w = previewWidth
	a.ov.frame = mygo.Rectangle{X: 0, Y: 326, Width: previewWidth + 2*layout.Pad, Height: 496}
	a.ov.projection.view.SessionID = "left-edge"
	a.box = rewriteBox{open: kind == store.KindRewrite, shown: true, area: ovTestArea}
	a.prefs.Features.CardFrames = map[string]settings.CardFrame{
		recordingSizeKey: {W: previewWidth},
	}

	if kind == store.KindRewrite {
		preview = a.boxFrame()
		a.box.frame = preview // the native boxSync has placed the preview
		a.prefs.Features.CardFrames[string(kind)] = settings.CardFrame{W: resultWidth}
		result = a.boxFrame()
		return preview, result
	}

	preview = a.overlayFrame(ovRecording, previewWidth, 76)
	a.ov.frame = preview
	result = a.overlayFrame(ovAnswer, resultWidth, 87)
	return preview, result
}

// TestResultKeepsThePreviewLeftEdge reproduces the beta's 0/476 -> -18/596
// jump. Rewrite draws in its own box, while Transcribe and Translate use the
// session overlay, but a result that grows must keep the preview's left edge
// in every card.
func TestResultKeepsThePreviewLeftEdge(t *testing.T) {
	const previewWidth, resultWidth = 476, 596
	for _, kind := range []store.Kind{store.KindRewrite, store.KindTranslate, store.KindTranscribe} {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			preview, result := driveCardLeftEdge(t, a, kind, resultWidth)
			t.Logf("preview=%d/%d result=%d/%d", preview.X, preview.Width-2*layout.Pad, result.X, result.Width-2*layout.Pad)
			if preview.Width != previewWidth+2*layout.Pad {
				t.Fatalf("preview = %+v, want centred content width %d", preview, previewWidth)
			}
			if result.Width != resultWidth+2*layout.Pad {
				t.Fatalf("result = %+v, want content width %d", result, resultWidth)
			}
			if result.X != preview.X {
				t.Errorf("result left edge moved from %d to %d: preview=%+v result=%+v", preview.X, result.X, preview, result)
			}
		})
	}
}
