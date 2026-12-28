package main

// The answer card and its recording preview share one width source.

import (
	"math"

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

func cardResultMainText(label string) ovSized { return ovSized{label, 13, 500, 0, "", 0} }

func cardResultLanguageText(label string) ovSized {
	return ovSized{label, layout.CardHintSize, 600, 0, "", 0}
}

// sessionCardResultMinWidth measures the room the result's footer controls
// need. It follows cardFooter's children: the main action, then its optional
// language, copy, follow-up and more controls. The width includes the card's
// two horizontal paddings and the row gaps, so a compact preview can grow to
// the measured content width without using a feature-wide fixed minimum.
func sessionCardResultMinWidth(card *sessionCardViewState, measure func(ovSized) (float32, bool)) (int, bool) {
	if card == nil {
		return 0, true
	}
	exact := true
	textWidth := func(key ovSized) float32 {
		w, ok := measure(key)
		exact = exact && ok
		return w
	}

	var main float32
	if key, label, _, _ := cardMain(card); key != "" {
		main = textWidth(cardResultMainText(label)) + 2*12
	}

	var controls float32
	count := 0
	add := func(w float32) {
		if count > 0 {
			controls += 4
		}
		controls += w
		count++
	}
	if sessionCardLanguageCapsule(card) {
		label := textWidth(cardResultLanguageText(card.LanguageLabel))
		add(min(label, layout.CardLangMaxW) + 2*(10-layout.Border) + 2*layout.Border + 6 + 10)
	}
	if !card.Failed && !card.Empty && !card.ReadOnly {
		add(layout.CardBtn)
	}
	if !card.Failed && !card.Empty && (card.CanStop || card.CanFollowUp) {
		add(layout.CardBtn)
	}
	if !card.Failed && !card.Empty && !card.Busy {
		add(layout.CardBtn)
	}

	width := main
	if controls > 0 {
		if width > 0 {
			width += 8 // the main action, the spacer and the controls' gaps
		}
		width += controls
	}
	if width == 0 {
		return 0, exact
	}
	return int(math.Ceil(float64(width + 2*layout.CardPadX))), exact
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
