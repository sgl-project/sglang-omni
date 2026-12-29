package main

// The answer card and its recording preview share one width source.

import (
	"math"
	"strings"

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

// sessionCardFinishedResult is the card the preview reserves room for. Work
// in progress may show Stop or Use transcript, but it will finish with the
// result's own main action and with Copy, Ask and More. More's room is needed
// from the first preview, not from the frame that sets Busy off.
func sessionCardFinishedResult(card *sessionCardViewState) sessionCardViewState {
	finished := *card
	if finished.Failed || finished.Empty {
		return finished
	}
	finished.Busy, finished.Writing = false, false
	finished.CanStop, finished.CanStopAnswer, finished.CanUseTranscript, finished.CanRetry = false, false, false, false
	finished.Copied = false
	finished.CanFollowUp = finished.Kind == "translate" || finished.Kind == "rewrite"
	return finished
}

// sessionCardPreviewResultCard is the finished result a recording or working
// pill leads to. Its labels come from the pill, so the preview measures the
// controls that will actually be drawn.
func sessionCardPreviewResultCard(pill *sessionPillViewState) sessionCardViewState {
	return sessionCardViewState{
		Kind:          pill.Kind,
		LanguageLabel: strings.TrimPrefix(pill.LangText, "→ "),
		ReadOnly:      pill.ReadOnly,
		Replace:       pill.Replace,
	}
}

// sessionCardReservePreviewResultWidth applies the finished result's minimum
// to the recording and working faces, and hands that same width to the answer.
// A text-bearing compact preview also reserves the working controls it may
// grow into, so polishing or slow work never widens it.
func sessionCardReservePreviewResultWidth(state *sessionOverlayViewState, model *sessionOverlayLayout, measure func(ovSized) (float32, bool), compact bool) {
	if (state.Mode != ovRecording && state.Mode != ovWorking) || state.Pill.Kind == "" {
		return
	}
	previewCard := sessionCardPreviewResultCard(&state.Pill)
	minimum, exact := sessionCardResultMinWidth(&previewCard, measure)
	model.Width = max(model.Width, minimum)
	model.Exact = model.Exact && exact
	centered := compact && state.Mode == ovRecording && state.Pill.LiveText != "" &&
		(state.Pill.Kind == "transcribe" || state.Pill.Kind == "translate")
	if centered {
		pill := state.Pill
		pill.CanSkip = pill.Kind == "transcribe"
		pill.Slow = true
		working, workingExact := workingCapsuleW(&pill, measure)
		model.Width = max(model.Width, working)
		model.Exact = model.Exact && workingExact
	}
	if state.Mode == ovRecording {
		if model.LiveID == state.SessionID {
			model.LiveWidth = max(model.LiveWidth, model.Width)
		} else {
			model.LiveID, model.LiveWidth = state.SessionID, model.Width
		}
	}
}

// workingCapsuleW is the working capsule's width (pillWorkingCapsule): the
// glowing word from layout.WorkPadX, Use transcript while the language model
// polishes, and the cancel once the work is slow, WorkGap apart.
func workingCapsuleW(pill *sessionPillViewState, measure func(ovSized) (float32, bool)) (int, bool) {
	w, exact := measure(glowText(pill.WorkingLabel))
	row := float32(layout.WorkPadX) + w
	if pill.CanSkip {
		skip, skipExact := measure(pillSkipText())
		exact = exact && skipExact
		row += layout.WorkGap + pillSkipWidth(skip)
	}
	if !pill.Slow {
		return int(math.Ceil(float64(row + layout.WorkPadX))), exact
	}
	row += layout.WorkGap + layout.CtrlBtn + layout.WorkEndPad
	return int(math.Ceil(float64(row))), exact
}

func cardResultMainKeyText(shortcut string) ovSized { return ovSized{shortcut, 10, 500, 0, "", 0} }

// cardResultMainShortcut is the persistently visible key cap cardFooter draws
// after the main action. A Replace result shows Return even before the preview
// becomes the answer, so its width must be reserved with the Replace label.
// Other actions' caps appear only on hover and do not change the reserved size.
func cardResultMainShortcut(card *sessionCardViewState) string {
	key, _, _, _ := cardMain(card)
	if key == "ov-card-insert" && card.Replace {
		return "↵"
	}
	return ""
}

func sessionCardResultFooterTexts(card *sessionCardViewState) []ovSized {
	if card == nil {
		return nil
	}
	finished := sessionCardFinishedResult(card)
	var texts []ovSized
	if key, label, _, _ := cardMain(&finished); key != "" {
		texts = append(texts, cardResultMainText(label))
	}
	if shortcut := cardResultMainShortcut(&finished); shortcut != "" {
		texts = append(texts, cardResultMainKeyText(shortcut))
	}
	if sessionCardLanguageCapsule(&finished) {
		texts = append(texts, cardResultLanguageText(finished.LanguageLabel))
	}
	return texts
}

// sessionCardResultMinWidth measures the room the finished result's footer
// controls need. It follows cardFooter's children: the main action, then its
// optional language, copy, follow-up and more controls. The width includes the
// card's two horizontal paddings and the row gaps, so every preview and result
// state uses the same content measurement instead of a feature-wide constant.
func sessionCardResultMinWidth(card *sessionCardViewState, measure func(ovSized) (float32, bool)) (int, bool) {
	if card == nil {
		return 0, true
	}
	finished := sessionCardFinishedResult(card)
	card = &finished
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
	if shortcut := cardResultMainShortcut(card); shortcut != "" {
		// cardGreen adds (6 + width) around its key cap, where the cap is at
		// least 16 wide and grows with the shortcut text and its two borders.
		keyW := max(16, float32(math.Ceil(float64(textWidth(cardResultMainKeyText(shortcut)))))+2*(3+vLineWidth))
		main += 6 + keyW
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
	if !card.Failed && !card.Empty {
		add(layout.CardBtn) // More, including while the result is busy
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
