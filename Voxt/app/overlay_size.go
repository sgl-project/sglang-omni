package main

// Overlay text measurement keys and deferred view measurement. The session
// owner stores posted measurements and computes the native face size.

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type ovSized struct {
	text   string
	size   float32
	weight int
	wrap   float32
	font   string
	lineH  float32 // of the live text in lines, drawn with this height for every line
}

// long reports whether key is a long result's text, which its view measures
// as it draws it.
func (key ovSized) long() bool { return key.size == layout.CardLongSize && key.wrap > 0 }

// liveLines reports whether key is the live text in lines, layout.LineH each.
func (key ovSized) liveLines() bool { return key.lineH > 0 }

func (key ovSized) span() ui.Span {
	return ui.Span{Text: key.text, Size: key.size, Weight: key.weight, Font: key.font}
}

type ovMeasured struct{ w, h float32 }

func liveTextKey(text, font string) ovSized {
	return ovSized{text, layout.LiveSize, readingWeight(font, layout.LiveWeight), 0, font, 0}
}

func liveLinesKey(text, font string, wrap float32) ovSized {
	return ovSized{text, layout.LiveSize, readingWeight(font, layout.LiveWeight), wrap, font, layout.LineH}
}

// linesMinH is the least height the recording bar with lines is dragged to.
var linesMinH = layout.LinesHeight(cardResizeBodyMin)

// linesWrap is where the live text wraps in a face w wide.
func linesWrap(w int) float32 { return float32(w - 2*layout.LivePadX) }

// linesFace is the bar's size with text in lines, its row rowW wide: as
// high as the text, up to eight whole lines or the size the user dragged it
// to.
func linesFace(pill *sessionPillViewState, text string, rowW int, input sessionOverlayLayoutInput) (int, int, bool) {
	w, most := max(layout.LinesW, rowW), layout.LinesHeight(layout.LinesMax*layout.LineH)
	if pill.Frame.W > 0 {
		w, most = layout.FitFace(pill.Frame.W, cmp.Or(pill.Frame.H, most), max(layout.LinesMinW, rowW), linesMinH, input.WorkArea, input.Overlay.Margin)
		if input.Resizing {
			return w, most, true
		}
		most -= (most - layout.LinesHeight(0)) % layout.LineH
	}
	measured, exact := input.Measure(liveLinesKey(text, input.Overlay.ReadingFont, linesWrap(w)))
	h := layout.LinesHeight(0) - layout.LineH + max(int(math.Ceil(float64(measured.h))), layout.LineH)
	if last := input.Memory.LiveHeight; last > 0 { // a guess waits for the measured text, and a rewritten end takes no line back
		if !exact {
			h = last
		} else if input.Memory.LiveFaceW == w {
			h = max(h, last)
		}
	}
	return w, min(h, most), exact
}

func sceneText(name string) ovSized { return ovSized{name, layout.SceneSize, 0, 0, "", 0} }

func kindTitleText(title string) ovSized { return ovSized{title, 12, 600, 0, "", 0} }

// workingText is the bar's word for its work, at its right ("Polishing").

func pillQuoteText(quote string) ovSized { return ovSized{quote, layout.QuoteSize, 0, 0, "", 0} }

// quoteChipW is the quote chip's width for its text width w.
func quoteChipW(w float32) float32 {
	return min(w+2*layout.QuotePadX+layout.QuoteIconW, layout.QuoteMaxW)
}

// recordingPillRow is the width of the recording bar's row, as
// overlayPill lays it out (voice_pill.go): the mode's icon and
// name, the selection's quote and the Tab hint (the recording's time is
// not shown),
// the group's name (scene DIPs wide), Translate's language and the
// controls (cancel and stop), Gap apart; at most pillRowMax wide
// (pillRowFit says what gives way).
func recordingPillRow(pill *sessionPillViewState, scene float32, measure func(ovSized) (float32, bool)) (int, bool) {
	row, _, exact := pillRowFit(pill, scene, measure)
	return row, exact
}

// pillParts is what of the row shows: the Tab hint, where it fits.
type pillParts struct{ hint bool }

// pillRowFit is recordingPillRow's width and what shows in it. The Tab
// hint shows only where it fits under pillRowMax (Switch mode's tooltip
// says it too); past pillRowMax the quote and the language shrink; the
// mode's name stays.
func pillRowFit(pill *sessionPillViewState, scene float32, measure func(ovSized) (float32, bool)) (int, pillParts, bool) {
	exact := true
	width := func(key ovSized) float32 {
		w, ok := measure(key)
		exact = exact && ok
		return w
	}
	row := layout.IconSlot
	add := func(w float32) { row += layout.Gap + int(math.Ceil(float64(w))) }
	var parts pillParts
	add(width(kindTitleText(pill.Title)))
	if !pill.Starting && pill.Quote != "" {
		add(quoteChipW(width(pillQuoteText(pill.Quote))))
	}
	if scene > 0 {
		add(min(scene, layout.SceneMaxW))
	}
	if pill.LangText != "" {
		chip := chipW(width(langText(pill.LangText)))
		if pill.Title == pill.WorkingLabel {
			chip -= langArrowW // the working title has no language menu arrow
		}
		add(chip)
	}
	add(layout.CtrlW)
	if pill.TabHint != "" {
		if hint := layout.Gap + int(math.Ceil(float64(width(hintText(pill.TabHint))))); row+hint <= pillRowMax {
			row, parts.hint = row+hint, true
		}
	}
	return min(row, pillRowMax), parts, exact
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

func glowText(text string) ovSized { return ovSized{text, layout.WorkSize, 500, 0, "", 0} }

// pillSkipText matches cardPrimary's cardLabel, so the native width and the
// button drawn in the pill use the same measurement.
func pillSkipText() ovSized {
	return ovSized{i18n.T("Use transcript"), layout.CardHintSize, 600, 0, "", 0}
}

// pillSkipWidth includes cardPrimary's horizontal padding and border.
func pillSkipWidth(textWidth float32) float32 { return textWidth + 20 }

// pillSkipWidthAtMeasure is the drawn button's width at c's text scale.
func pillSkipWidthAtMeasure(c *ui.Context) float32 {
	w, _ := c.MeasureText(0, pillSkipText().span())
	return pillSkipWidth(w)
}

// pillRowMax is the widest the pill's row is (the row holds the
// mode, the quote, the hint and the languages; the live line under it
// stays at most layout.LiveTextW).
const pillRowMax = 440 + langArrowW

func noticeText(text string) ovSized { return ovSized{text, layout.NoticeSize, 0, 0, "", 0} }

type sessionOverlayLayoutStyle struct {
	Position     string  `json:"position"`
	Opacity      float64 `json:"opacity"`
	Radius       float64 `json:"radius"`
	Margin       float64 `json:"margin"`
	ShowTime     bool    `json:"show_time"`
	LiveLines    bool    `json:"live_lines"`
	HideLiveText bool    `json:"hide_live_text,omitempty"`
	Black        bool    `json:"black,omitempty"`
	Dark         bool    `json:"dark,omitempty"` // note (luojiaxuan): settings.Overlay.Dark
	ReadingFont  string  `json:"reading_font,omitempty"`
}

type sessionOverlayLayoutMemory struct {
	LiveID       string
	LiveWidth    int
	LiveHeight   int // of the text in lines (linesFace), in a face LiveFaceW wide
	LiveFaceW    int
	StreamHeight float32
}

type sessionOverlayLayoutInput struct {
	Measure        func(ovSized) (ovMeasured, bool)
	WorkArea       mygo.Rectangle
	Overlay        sessionOverlayLayoutStyle
	Memory         sessionOverlayLayoutMemory
	Measured       map[ovSized]ovMeasured
	PreviewHeights map[string]int
	Reveal         bool
	Resizing       bool // the recording bar's edge is held
	// StablePreview keeps the preview's first width while its working title
	// replaces the mode name.
	StablePreview bool
	// PreviewCard is the card whose configured size owns a recording preview.
	// It is set only when the feature has a size or a dragged frame.
	PreviewCard *sessionCardViewState
}

// sessionOverlayLayoutFor computes the native face model without owning an
// app or a window.
func sessionOverlayLayoutFor(state *sessionOverlayViewState, input sessionOverlayLayoutInput) sessionOverlayLayout {
	model := sessionOverlayLayout{
		Radius: float32(input.Overlay.Radius), Alpha: layout.FaceAlpha(input.Overlay.Opacity),
		ReadingFont: input.Overlay.ReadingFont,
		ShowTime:    input.Overlay.ShowTime, LiveLines: input.Overlay.LiveLines, Top: input.Overlay.Position == "top", DarkFace: input.Overlay.Dark, BlackFace: input.Overlay.Black,
		Reveal: input.Reveal, Measured: input.Measured, Exact: true,
		LiveID: input.Memory.LiveID, LiveWidth: input.Memory.LiveWidth, LiveHeight: input.Memory.LiveHeight, LiveFaceW: input.Memory.LiveFaceW, StreamHeight: input.Memory.StreamHeight,
	}
	if model.LiveID != state.SessionID {
		input.Memory.LiveHeight, model.LiveHeight = 0, 0
	}
	measureWidth := func(key ovSized) (float32, bool) {
		measured, exact := input.Measure(key)
		return measured.w, exact
	}
	measureHeight := func(key ovSized) (float32, bool) {
		measured, exact := input.Measure(key)
		return measured.h, exact
	}
	configuredWidth := 0
	switch state.Mode {
	case ovAnswer:
		card := state.Card
		if card == nil {
			model.Width, model.Height = layout.CardSizes[0].W, layout.CardChrome
			break
		}
		width := sessionCardConfiguredWidth(card, input.WorkArea, input.Overlay.Margin)
		controlsExact := true
		if previewWidth, ok := sessionCardPreviewWidth(state.SessionID, card, input.Memory); ok {
			// Measure and draw the answer at the preview's width. With captions
			// off its compact preview may be narrower than the result controls;
			// grow only that inherited width, once, to the measured content minimum.
			width = previewWidth
			if !input.Overlay.LiveLines {
				minimum, exact := sessionCardResultMinWidth(card, measureWidth)
				width, controlsExact = max(width, minimum), exact
			}
		}
		bodyMax := sessionOverlayCardBodyMax(card, input.WorkArea.Height, input.Overlay.Margin)
		body, streamHeight, exact := sessionOverlayCardBodyHeight(state.SessionID, card, measureHeight, input.PreviewHeights, bodyMax, input.Memory.StreamHeight, width, input.Overlay.Dark, input.Overlay.ReadingFont)
		if drawn, ok := input.Measured[cardContentKey(card, width-resultCloseSpace, input.Overlay.Dark, input.Overlay.ReadingFont)]; ok && !sessionCardGrowing(card) {
			body = min(max(body, int(math.Ceil(float64(drawn.h)))), bodyMax)
		}
		chrome := layout.CardChrome + sessionCardSessionsHeight(card) + sessionCardAttachmentHeight(card) + cardSourceHeight(card)
		if card.Message != "" {
			chrome += layout.CardMsgGap + layout.CardMsgH
		}
		model.CardScrolls = body >= bodyMax
		if card.Frame.H > 0 {
			fixed := min(max(card.Frame.H-chrome, cardResizeBodyMin), bodyMax)
			model.CardScrolls = body > fixed || model.CardScrolls
			body = fixed
		}
		model.Width, model.Height, model.Exact, model.StreamHeight = width, chrome+body, exact && controlsExact, streamHeight
		if len(card.Sessions) > 0 && input.WorkArea.Height > 0 && model.Height > input.WorkArea.Height {
			model.Height, model.CardScrolls = input.WorkArea.Height, true
		}
	case ovNotice:
		model.Width, model.Height = layout.NoticeW, layout.PillH
		if notice := state.Notice; notice != nil {
			textWidth, exact := measureWidth(noticeText(notice.Text))
			arrow := notice.Action != actionNone
			if notice.Tone == sessionNoticeMic { // its button is in words
				label, known := measureWidth(noticeText(notice.ActionLabel))
				textWidth, exact, arrow = textWidth+layout.Gap+label, exact && known, false
			}
			model.Width, model.Exact = layout.NoticeWidth(textWidth, arrow), exact
		}
	case ovRecording, ovWorking:
		pill := &state.Pill
		if input.PreviewCard != nil {
			configuredWidth = sessionCardConfiguredWidth(input.PreviewCard, input.WorkArea, input.Overlay.Margin)
			if input.Overlay.LiveLines {
				// Measure the wrapped preview at the answer card's width.
				configuredPill := *pill
				configuredPill.Frame.W, configuredPill.Frame.H = configuredWidth, 0
				pill = &configuredPill
			}
		}
		scene := float32(0)
		if pill.SceneText != "" {
			scene, model.Exact = measureWidth(sceneText(pill.SceneText))
		}
		if state.Mode == ovWorking {
			model.Width, model.Exact = workingCapsuleW(pill, measureWidth)
			model.Height = layout.WorkH
			if !input.Overlay.LiveLines {
				// The compact work capsule keeps the preview's geometry, just as
				// Translate and Rewrite do in their recording preview.
				if configuredWidth > 0 {
					model.Width = configuredWidth
				} else if input.Memory.LiveID == state.SessionID {
					model.Width = max(model.Width, input.Memory.LiveWidth)
				}
			}
			if input.Overlay.LiveLines && pill.LockedText != "" { // the recording's face, as it was
				rowW, exact := model.Width, false
				if model.LiveID == state.SessionID {
					rowW = max(rowW, model.LiveWidth)
				}
				model.Width, model.Height, exact = linesFace(pill, pill.LockedText, rowW, input)
				model.Exact = model.Exact && exact
			}
			break
		}
		row, rowExact := recordingPillRow(pill, scene, measureWidth)
		model.Exact = model.Exact && rowExact
		text := pill.LiveText
		hint := pill.LiveHint && pill.Starting // the starting icon says what it waits for: no text under the row
		if input.Overlay.LiveLines {
			rowW := row + 2*layout.LivePadX // it may be wider than the lines
			var exact bool
			model.Width, model.Height, exact = linesFace(pill, text, rowW, input)
			if text == "" || hint {
				// Reserve the first line while waiting, unless live text is off.
				if input.Overlay.HideLiveText {
					model.Height = layout.PillH
				} else if !input.Resizing {
					model.Height = layout.LiveH
				}
				break
			}
			model.Exact = model.Exact && exact
			model.LiveID, model.LiveWidth = state.SessionID, max(rowW, model.Width) // for when it works
			if exact {
				model.LiveHeight, model.LiveFaceW = model.Height, model.Width
			}
			if input.Resizing {
				model.LiveFaceW = 0 // held until the text is measured, no longer
			}
			break
		}
		model.Height = layout.PillH
		if text == "" || hint {
			model.Width = row + 2*layout.PillPadX
			if model.LiveID == state.SessionID {
				model.Width = max(model.Width, model.LiveWidth) // the row starts at the left: the face keeps its width, so the icon stays
			}
			break
		}
		model.Height = layout.LiveH
		textWidth, exact := measureWidth(liveTextKey(text, input.Overlay.ReadingFont))
		model.Width = layout.LiveWidth(row, textWidth)
		if model.LiveID == state.SessionID {
			model.Width = max(model.Width, model.LiveWidth)
		}
		model.Exact = model.Exact && exact
	default:
		model.Width, model.Height = layout.PillW, layout.PillH
	}
	if model.Height == layout.LiveH && state.Mode != ovAnswer {
		if model.LiveID != state.SessionID {
			model.LiveID, model.LiveWidth = state.SessionID, 0
		}
		if model.Exact {
			model.LiveWidth = max(model.LiveWidth, model.Width)
		}
	} else if model.LiveID != state.SessionID {
		model.LiveID, model.LiveWidth = "", 0
	}
	if state.Mode == ovRecording && (model.LiveID != state.SessionID || model.LiveWidth == 0) {
		// A preview with no live text yet owns its width too.
		model.LiveID, model.LiveWidth = state.SessionID, model.Width
	}
	if input.StablePreview && state.Mode == ovRecording {
		if input.Memory.LiveID == state.SessionID && input.Memory.LiveWidth > 0 {
			model.Width = input.Memory.LiveWidth
		}
		model.LiveID, model.LiveWidth = state.SessionID, model.Width
	}
	if configuredWidth > 0 && state.Mode == ovRecording {
		model.Width = configuredWidth
		model.LiveID, model.LiveWidth = state.SessionID, configuredWidth
	}
	if state.Mode != ovAnswer {
		model.Radius = min(model.Radius, float32(model.Height)/2)
	}
	return model
}

func sessionOverlayBlockHeight(card *sessionCardViewState, block sessionCardBlock, measureHeight func(ovSized) (float32, bool), previewHeight, width int, dark bool, font string) (float32, bool) {
	text, title, quote := sessionCardBlockText(block, width, dark, font)
	height, exact := measureHeight(text)
	if previewHeight > 0 {
		height, exact = float32(previewHeight), true
	}
	if block.Kind == sessionCardProblem {
		height = max(height, layout.ProblemIcon)
	}
	if block.Kind == sessionCardBubble {
		height += 2 * layout.BubblePadY
		if title.text != "" {
			titleHeight, ok := measureHeight(title)
			height, exact = height+titleHeight+layout.BubbleTitleGap, exact && ok
		}
		if quote.text != "" {
			quoteHeight, ok := measureHeight(quote)
			height, exact = height+quoteGap+quoteHeight, exact && ok
			if block.Cut {
				height += quoteGap + quoteToggleH
			}
		}
	}
	return height, exact
}

// sessionCardGrowing says the card's answer is still being written: the
// card grows with it, a line at a time.
func sessionCardGrowing(card *sessionCardViewState) bool {
	return card.Writing || card.Conversation && card.Busy && !card.Recording
}

// cardContentKey names the card's blocks as cardBody draws them, at a
// width on a face, for the card to grow to their drawn height: the sum of
// the blocks' measured heights can fall short of it (wall 176).
func cardContentKey(card *sessionCardViewState, width int, dark bool, font string) ovSized {
	var b strings.Builder
	fmt.Fprintf(&b, "card %s %t %q", card.ID, dark, font)
	for index := 0; index < sessionCardBlockCount(card); index++ {
		block := sessionCardBlockAt(card, index)
		fmt.Fprintf(&b, "\x00%s %t %t %d %q %q %q", block.Kind, block.Open, block.User, len(block.Images), block.Title, block.Quote, block.Text)
	}
	return ovSized{text: b.String(), wrap: float32(width), font: "card content"}
}

func sessionCardAttachmentHeight(card *sessionCardViewState) int {
	if card != nil && (card.Attachment != "" || card.ThumbnailCount > 0 || card.InputCount > 0) {
		return layout.CardAttachH
	}
	return 0
}

// cardBodyLeast is the text a card always has room for: five lines.
const cardBodyLeast = 5 * layout.CardLongLine

func sessionOverlayCardBodyMax(card *sessionCardViewState, workAreaHeight int, margin float64) int {
	room := workAreaHeight - int(math.Round(margin)) - layout.Pad - layout.CardChrome - sessionCardSessionsHeight(card) - sessionCardAttachmentHeight(card)
	if card != nil && card.Message != "" {
		room -= layout.CardMsgGap + layout.CardMsgH
	}
	limit := max(room, layout.CardBodyMax)
	if card != nil {
		limit = max(limit-sessionCardAttachmentHeight(card), 0)
		if !card.Conversation && card.Frame.H == 0 {
			taken := layout.CardChrome + sessionCardSessionsHeight(card) + sessionCardAttachmentHeight(card) + cardSourceHeight(card)
			if card.Message != "" {
				taken += layout.CardMsgGap + layout.CardMsgH
			}
			limit = min(limit, max(layout.CardLimit(workAreaHeight)-taken, cardBodyLeast))
		}
	}
	return limit
}

func sessionOverlayCardBodyHeight(sessionID string, card *sessionCardViewState, measureHeight func(ovSized) (float32, bool), previewHeights map[string]int, bodyMax int, previousStreamHeight float32, width int, dark bool, font string) (int, float32, bool) {
	var height float32
	exact := true
	streamHeight := previousStreamHeight
	for index := 0; index < sessionCardBlockCount(card); index++ {
		block := sessionCardBlockAt(card, index)
		blockIndex := index
		if !card.Conversation {
			blockIndex = -1
		}
		previewHeight := previewHeights[sessionCardPreviewKey(sessionID, card, blockIndex)]
		blockHeight, ok := sessionOverlayBlockHeight(card, block, measureHeight, previewHeight, width-resultCloseSpace, dark, font)
		height += sessionCardBlockGap(block, index) + blockHeight
		exact = exact && ok
	}
	if sessionCardGrowing(card) {
		if exact { // never lower: a guess ran long, or the text took its long form
			streamHeight = max(streamHeight, height)
			height = streamHeight
		} else if streamHeight > 0 {
			height = streamHeight
		} else {
			streamHeight = height
		}
	}
	return min(int(math.Ceil(float64(height))), bodyMax), streamHeight, exact
}

func sessionOverlayTexts(state *sessionOverlayViewState, layoutState sessionOverlayLayout) []ovSized {
	var texts []ovSized
	switch state.Mode {
	case ovNotice:
		if notice := state.Notice; notice != nil {
			texts = append(texts, noticeText(notice.Text), noticeText(notice.ActionLabel))
		}
	case ovRecording, ovWorking:
		pill := &state.Pill
		if pill.SceneText != "" {
			texts = append(texts, sceneText(pill.SceneText))
		}
		if state.Mode == ovWorking {
			texts = append(texts, glowText(pill.WorkingLabel))
			if pill.LockedText != "" && layoutState.LiveLines {
				texts = append(texts, liveLinesKey(pill.LockedText, layoutState.ReadingFont, linesWrap(layoutState.Width)))
			}
			break
		}
		texts = append(texts, kindTitleText(pill.Title))
		if !pill.Starting && pill.Quote != "" {
			texts = append(texts, pillQuoteText(pill.Quote))
		}
		if pill.TabHint != "" {
			texts = append(texts, hintText(pill.TabHint))
		}
		if pill.LangText != "" {
			texts = append(texts, langText(pill.LangText))
		}
		if pill.LiveText != "" && layoutState.LiveLines && !pill.LiveHint {
			texts = append(texts, liveLinesKey(pill.LiveText, layoutState.ReadingFont, linesWrap(layoutState.Width)))
		} else if pill.LiveText != "" {
			texts = append(texts, liveTextKey(pill.LiveText, layoutState.ReadingFont))
		}
	case ovAnswer:
		if card := state.Card; card != nil {
			if key, label, _, _ := cardMain(card); key != "" {
				texts = append(texts, cardResultMainText(label))
			}
			if sessionCardLanguageCapsule(card) {
				texts = append(texts, cardResultLanguageText(card.LanguageLabel))
			}
		}
		for index := 0; index < sessionCardBlockCount(state.Card); index++ {
			text, title, quote := sessionCardBlockText(sessionCardBlockAt(state.Card, index), layoutState.Width, layoutState.DarkFace, layoutState.ReadingFont)
			texts = append(texts, text)
			if title.text != "" {
				texts = append(texts, title)
			}
			if quote.text != "" {
				texts = append(texts, quote)
			}
		}
	}
	return texts
}

// measureText is key's size as the overlay draws it.
func measureText(c *ui.Context, key ovSized) (float32, float32) {
	if key.liveLines() {
		return key.wrap, key.lineH * float32(len(wrappedLines(key.text, key.size, key.weight, key.font, key.wrap)))
	}
	return c.MeasureText(key.wrap, key.span())
}

func sessionOverlayMeasure(context *ui.Context, state *sessionOverlayViewState, layoutState sessionOverlayLayout, onMeasured func([]sessionOverlayMeasurement)) {
	var measurements []sessionOverlayMeasurement
	var keys []ovSized
	for _, key := range sessionOverlayTexts(state, layoutState) {
		if _, ok := layoutState.Measured[key]; ok || key.long() || slices.Contains(keys, key) {
			continue
		}
		width, height := measureText(context, key)
		keys = append(keys, key)
		measurements = append(measurements, sessionOverlayMeasurement{Key: key, Width: width, Height: height})
	}
	if len(measurements) > 0 && onMeasured != nil {
		onMeasured(measurements)
	}
}

// cardSourceHeight is the height of the line about the source, and of the
// source under it.
func cardSourceHeight(card *sessionCardViewState) int {
	switch {
	case card == nil || card.SourceLine == "":
		return 0
	case !card.SourceOpen:
		return layout.CardSourceH + layout.CardSourceGap
	}
	return layout.CardSourceH + 3*layout.CardSourceGap + card.SourceLines*layout.CardSourceLine
}
