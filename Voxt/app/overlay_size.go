package main

// Overlay text measurement keys and deferred view measurement. The session
// owner stores posted measurements and computes the native face size.

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type ovSized struct {
	text   string
	size   float32
	weight int
	wrap   float32
	font   string
}

func (key ovSized) span() ui.Span {
	return ui.Span{Text: key.text, Size: key.size, Weight: key.weight, Font: key.font}
}

type ovMeasured struct{ w, h float32 }

func liveTextKey(text, font string) ovSized {
	return ovSized{text, layout.LiveSize, readingWeight(font, layout.LiveWeight), 0, font}
}

func liveLinesKey(text, font string) ovSized {
	return ovSized{text, layout.LiveSize, readingWeight(font, layout.LiveWeight), layout.LinesTextW, font}
}

func sceneText(name string) ovSized { return ovSized{name, layout.SceneSize, 0, 0, ""} }

func kindTitleText(title string) ovSized { return ovSized{title, 12, 500, 0, ""} }

func pillQuoteText(quote string) ovSized { return ovSized{quote, layout.QuoteSize, 0, 0, ""} }

// quoteChipW is the quote chip's width for its text width w.
func quoteChipW(w float32) float32 { return min(w+2*layout.QuotePadX, layout.QuoteMaxW) }

func capsuleText(text string) ovSized { return ovSized{text, 11, 600, 0, ""} }

func durationText(text string) ovSized { return ovSized{text: text, size: 12, font: "monospace"} }

// recordingPillRow is the width of the pill's row (working: the working
// pill's): the icon, the feature's name, the waveform's or loader's slot,
// the time with showTime, the group's name (scene DIPs wide), the
// capsules. The name shows while it records (but while it starts) and
// while it works on a recording; there a capsule takes its room with the
// loader (layout.LoaderSlotW), so the row is as wide as the recording's
// and the icon stays put (overlayPill's pillRowNamed).
func recordingPillRow(pill *sessionPillViewState, working, showTime bool, scene float32, measure func(ovSized) (float32, bool)) (int, bool) {
	row := layout.RowWidth(scene)
	exact := true
	named := !pill.Starting && (!working || pill.Heard)
	title := float32(0)
	if named {
		width, ok := measure(kindTitleText(pill.Title))
		title, exact = width, ok
		row += layout.Gap + int(math.Ceil(float64(width)))
	}
	if !working && named && pill.Quote != "" {
		width, ok := measure(pillQuoteText(pill.Quote))
		row += layout.Gap + int(math.Ceil(float64(quoteChipW(width))))
		exact = exact && ok
	}
	if showTime {
		width, ok := measure(durationText(pill.ElapsedText))
		row += layout.Gap + int(math.Ceil(float64(width)))
		exact = exact && ok
	}
	capsules := float32(0)
	if working {
		capsules = pillCapsules(pill, func(key ovSized) float32 {
			width, ok := measure(key)
			exact = exact && ok
			return width
		})
	}
	switch {
	case capsules > 0 && named:
		// The name and the waveform's slot give way to the loader and
		// the capsules: as wide, or wider when they do not fit.
		row += int(math.Ceil(float64(layout.LoaderSlotW(title, capsules)+capsules))) - int(math.Ceil(float64(title))) - layout.WaveSlotW
	case capsules > 0:
		row += layout.Gap + int(math.Ceil(float64(capsules)))
	}
	return row, exact
}

func noticeText(text string) ovSized { return ovSized{text, layout.NoticeSize, 0, 0, ""} }

type sessionOverlayLayoutStyle struct {
	Position    string  `json:"position"`
	Opacity     float64 `json:"opacity"`
	Radius      float64 `json:"radius"`
	Margin      float64 `json:"margin"`
	ShowTime    bool    `json:"show_time"`
	LiveLines   bool    `json:"live_lines"`
	Dark        bool    `json:"dark,omitempty"` // note (luojiaxuan): settings.Overlay.Dark
	ReadingFont string  `json:"reading_font,omitempty"`
}

type sessionOverlayLayoutMemory struct {
	LiveID       string
	LiveWidth    int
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
}

const streamGrowStep = 4 * 19

// streamHeadroom is the room a card keeps under a streaming answer's
// text: a line of it (14 pt Markdown at 1.5 leading) and a little. The
// view measures a new text in the frame that first draws it, and the card
// grows to it a turn of the main loop later, so the frame between draws
// the next line in this room instead of past the body (#3836 feedback).
const streamHeadroom = 26

// sessionOverlayLayoutFor computes the native face model without owning an app or a window.
func sessionOverlayLayoutFor(state *sessionOverlayViewState, input sessionOverlayLayoutInput) sessionOverlayLayout {
	model := sessionOverlayLayout{
		Radius: float32(input.Overlay.Radius), Alpha: float32(min(max(input.Overlay.Opacity, 0.5), 1)),
		ReadingFont: input.Overlay.ReadingFont,
		ShowTime:    input.Overlay.ShowTime, LiveLines: input.Overlay.LiveLines, Top: input.Overlay.Position == "top", DarkFace: input.Overlay.Dark,
		Reveal: input.Reveal, Measured: input.Measured, Exact: true,
		LiveID: input.Memory.LiveID, LiveWidth: input.Memory.LiveWidth, StreamHeight: input.Memory.StreamHeight,
	}
	measureWidth := func(key ovSized) (float32, bool) {
		measured, exact := input.Measure(key)
		return measured.w, exact
	}
	measureHeight := func(key ovSized) (float32, bool) {
		measured, exact := input.Measure(key)
		return measured.h, exact
	}
	switch state.Mode {
	case ovAnswer:
		card := state.Card
		if card == nil {
			model.Width, model.Height = layout.CardSizes[0].W, layout.CardChrome
			break
		}
		width := layout.CardSizes[card.SizeStep].Width(input.WorkArea, input.Overlay.Margin)
		if card.Frame.W > 0 { // dragged to this size (wall 145)
			width = min(max(card.Frame.W, layout.AnswerW), layout.CardFillW(input.WorkArea, input.Overlay.Margin))
		}
		bodyMax := sessionOverlayCardBodyMax(card, input.WorkArea.Height, input.Overlay.Margin)
		body, streamHeight, exact := sessionOverlayCardBodyHeight(state.SessionID, card, measureHeight, input.PreviewHeights, bodyMax, input.Memory.StreamHeight, width, input.Overlay.Dark, input.Overlay.ReadingFont)
		if drawn, ok := input.Measured[cardContentKey(card, width, input.Overlay.Dark, input.Overlay.ReadingFont)]; ok && !sessionCardGrowing(card) {
			body = min(max(body, int(math.Ceil(float64(drawn.h)))), bodyMax)
		}
		chrome := layout.CardChrome + sessionCardSessionsHeight(card) + sessionCardAttachmentHeight(card)
		if card.Message != "" {
			chrome += layout.CardMsgGap + layout.CardMsgH
		}
		model.CardScrolls = body >= bodyMax
		if card.Frame.H > 0 {
			fixed := min(max(card.Frame.H-chrome, cardResizeBodyMin), bodyMax)
			model.CardScrolls = body > fixed || model.CardScrolls
			body = fixed
		}
		model.Width, model.Height, model.Exact, model.StreamHeight = width, chrome+body, exact, streamHeight
	case ovNotice:
		model.Width, model.Height = layout.NoticeW, layout.PillH
		if notice := state.Notice; notice != nil {
			textWidth, exact := measureWidth(noticeText(notice.Text))
			model.Width, model.Exact = layout.NoticeWidth(textWidth, notice.Action != actionNone), exact
		}
	case ovRecording, ovWorking:
		pill := &state.Pill
		scene := float32(0)
		if pill.SceneText != "" {
			scene, model.Exact = measureWidth(sceneText(pill.SceneText))
		}
		row, rowExact := recordingPillRow(pill, state.Mode != ovRecording, input.Overlay.ShowTime && (state.Mode == ovRecording || pill.Heard), scene, measureWidth)
		model.Exact = model.Exact && rowExact
		text, hint := pill.LiveText, pill.LiveHint
		if input.Overlay.LiveLines {
			model.Width = layout.LinesW
			if text == "" || hint {
				model.Height, model.Exact = layout.LinesHeight(0), true
				break
			}
			textHeight, exact := measureHeight(liveLinesKey(text, input.Overlay.ReadingFont))
			model.Height, model.Exact = layout.LinesHeight(textHeight), exact
			break
		}
		model.Height = layout.PillH
		if text == "" {
			model.Width = row + 2*layout.PillPadX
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

// sessionCardGrowing says the card's answer is still being written, so
// the card grows with it a line ahead (streamHeadroom).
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

func sessionOverlayCardBodyMax(card *sessionCardViewState, workAreaHeight int, margin float64) int {
	room := workAreaHeight - int(math.Round(margin)) - layout.Pad - layout.CardChrome - sessionCardSessionsHeight(card) - sessionCardAttachmentHeight(card)
	if card != nil && card.Message != "" {
		room -= layout.CardMsgGap + layout.CardMsgH
	}
	limit := max(room, layout.CardBodyMax)
	if card != nil {
		limit = max(limit-sessionCardAttachmentHeight(card), 0)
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
		blockHeight, ok := sessionOverlayBlockHeight(card, block, measureHeight, previewHeight, width, dark, font)
		height += sessionCardBlockGap(block, index) + blockHeight
		exact = exact && ok
	}
	if sessionCardGrowing(card) {
		height = float32(math.Ceil(float64((height+streamHeadroom)/streamGrowStep))) * streamGrowStep
		if exact {
			streamHeight = height
		} else if streamHeight > 0 {
			height = streamHeight
		}
	}
	return min(int(math.Ceil(float64(height))), bodyMax), streamHeight, exact
}

func sessionOverlayTexts(state *sessionOverlayViewState, layoutState sessionOverlayLayout) []ovSized {
	var texts []ovSized
	switch state.Mode {
	case ovNotice:
		if state.Notice != nil {
			texts = append(texts, noticeText(state.Notice.Text))
		}
	case ovRecording, ovWorking:
		pill := &state.Pill
		if pill.SceneText != "" {
			texts = append(texts, sceneText(pill.SceneText))
		}
		if state.Mode == ovRecording && !pill.Starting {
			texts = append(texts, kindTitleText(pill.Title))
			if pill.Quote != "" {
				texts = append(texts, pillQuoteText(pill.Quote))
			}
		}
		if state.Mode == ovRecording && layoutState.ShowTime {
			texts = append(texts, durationText(pill.ElapsedText))
		}
		if pill.CanSkip {
			texts = append(texts, capsuleText(pill.SkipLabel))
		}
		if pill.CanThink {
			texts = append(texts, capsuleText(pill.ThinkingLabel))
		}
		if pill.LiveText != "" && layoutState.LiveLines && !pill.LiveHint {
			texts = append(texts, liveLinesKey(pill.LiveText, layoutState.ReadingFont))
		} else if pill.LiveText != "" {
			texts = append(texts, liveTextKey(pill.LiveText, layoutState.ReadingFont))
		}
	case ovAnswer:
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

func sessionOverlayMeasure(context *ui.Context, state *sessionOverlayViewState, layoutState sessionOverlayLayout, onMeasured func([]sessionOverlayMeasurement)) {
	var measurements []sessionOverlayMeasurement
	var keys []ovSized
	for _, key := range sessionOverlayTexts(state, layoutState) {
		if _, ok := layoutState.Measured[key]; ok || slices.Contains(keys, key) {
			continue
		}
		width, height := context.MeasureText(key.wrap, key.span())
		keys = append(keys, key)
		measurements = append(measurements, sessionOverlayMeasurement{Key: key, Width: width, Height: height})
	}
	if len(measurements) > 0 && onMeasured != nil {
		onMeasured(measurements)
	}
}
