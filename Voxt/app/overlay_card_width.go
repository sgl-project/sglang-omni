package main

// The answer card and its recording preview share one width source.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// sessionCardPreviewWidth is the width the transcription preview owns for the
// answer that follows it in the same session, at every card size step.
func sessionCardPreviewWidth(sessionID string, card *sessionCardViewState, memory sessionOverlayLayoutMemory) (int, bool) {
	if card == nil || memory.LiveID != sessionID || memory.LiveWidth <= 0 || card.Frame.W > 0 {
		return 0, false
	}
	return memory.LiveWidth, true
}

// sessionCardConfiguredWidth is the one answer-card width from its size step,
// a dragged frame, and the room the work area leaves. A recording preview uses
// it too when the feature has a configured card size.
func sessionCardConfiguredWidth(card *sessionCardViewState, workArea mygo.Rectangle, margin float64) int {
	width := layout.CardSizes[card.SizeStep].Width(workArea, margin)
	if card.Frame.W > 0 { // dragged to this size (wall 145)
		width = min(max(card.Frame.W, layout.AnswerW), layout.CardFillW(workArea, margin))
	} else if card.Long {
		width = min(max(width, layout.CardLongW), layout.CardFillW(workArea, margin))
	}
	if len(card.Sessions) > 0 && workArea.Width > 0 {
		width = min(width, workArea.Width)
	}
	return width
}
