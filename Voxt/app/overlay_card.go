package main

// Answer-card text measurement keys and fixed block spacing. Session logic
// builds the displayed blocks; this file only maps them to their draw metrics.

import (
	"strconv"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func ovCardText(c *ui.Context) ui.Color { return tok(c.Theme()).Text }
func ovCardRule(c *ui.Context) ui.Color { return ovInk(c, 0.08) }

// answerCardUI is the card's view-local menu, quote and thumbnail state.
type answerCardUI struct {
	sessionAddOpen                            bool
	langOpen, thinkMenu, pillMenu, resultMenu bool
	sessionName                               string // the title being typed on the session row
	sessionShown                              int    // the session the row last scrolled into view
	quotesOpen                                map[int]bool
	// The answer's text (overlay_card_edit.go): being edited, as draft;
	// selection is what is selected in it.
	editing, editFocused, editDone bool
	closeAfterEscape               bool
	draft, selection               string
	pressedAt                      time.Time
	thumbs                         []*ui.Bitmap
	preview                        int
	previewScroll                  ui.ScrollState
	sourceOpen                     bool // what a long translation was made from shows
}

const resultCloseSpace = 26

const quoteGap, quoteToggleH, quoteSize = layout.BubbleTitleGap, 16, 12

type sessionOverlayPreviewRequest struct {
	key             string
	text            ovSized
	textColor, link uiColor
	background      uiColor
	blockIndex      int
	streaming, dark bool // note (luojiaxuan): dark is the face's (settings.Overlay.Dark)
	bodyHeight      float32
}

// note (luojiaxuan): previewInput is the WebView page a request asks for, in the face's
// colour scheme.
func (request sessionOverlayPreviewRequest) previewInput(scale float64) transcriptPreviewInput {
	if scale <= 0 {
		scale = 1
	}
	rightPadding := float32(0)
	if request.blockIndex < 0 {
		rightPadding = layout.CardInset
	}
	return transcriptPreviewInput{
		key: request.key, source: request.text.text, font: request.text.font, size: request.text.size * float32(scale),
		rightPadding: rightPadding * float32(scale), text: request.textColor, link: request.link, background: request.background,
		dark: request.dark, streaming: request.streaming,
	}
}

func sessionCardPreviewKey(sessionID string, card *sessionCardViewState, blockIndex int) string {
	key := card.ID
	if key == "" {
		key = sessionID
	}
	if blockIndex >= 0 {
		key += "/" + strconv.Itoa(blockIndex)
	}
	return key
}

func newSessionOverlayPreviewRequest(context *ui.Context, sessionID string, card *sessionCardViewState, block sessionCardBlock, blockIndex int, textColor uiColor, bodyHeight float32, width int, font string) sessionOverlayPreviewRequest {
	text, _, _ := sessionCardBlockText(block, width, context.Theme().Dark, font)
	background := voiceFaceFill(context.Theme(), 1)
	return sessionOverlayPreviewRequest{
		key: sessionCardPreviewKey(sessionID, card, blockIndex), text: text,
		textColor: textColor, link: tok(context.Theme()).AccentInk, background: background,
		blockIndex: blockIndex, streaming: block.Live, dark: context.Theme().Dark, bodyHeight: bodyHeight,
	}
}

func sessionCardBlockCount(card *sessionCardViewState) int {
	if card == nil {
		return 0
	}
	return len(card.Blocks) + card.LiveCount
}

func sessionCardBlockAt(card *sessionCardViewState, index int) sessionCardBlock {
	var block sessionCardBlock
	if index < len(card.Blocks) {
		block = card.Blocks[index]
	} else {
		block = card.Live[index-len(card.Blocks)]
	}
	block.Long = card.Long && !block.User && (block.Kind == sessionCardBody || block.Kind == sessionCardBubble)
	return block
}

// sessionCardBlockText maps a block to its draw metrics at the card's
// resolved width (layout.CardSize.Width: the fill size follows the work
// area, so the step alone does not say how wide the card is).
// note (luojiaxuan): dark is the face's (settings.Overlay.Dark): the light face titles an
// answer larger.
func sessionCardBlockText(block sessionCardBlock, width int, dark bool, font string) (text, title, quote ovSized) {
	// The text keeps CardPadX on both sides; the scroller's room
	// (CardInset) is in the card's padding, right of the text.
	bodyWidth := float32(width - 2*layout.CardPadX)
	switch block.Kind {
	case sessionCardProblem:
		return ovSized{block.Text, layout.CardTextSize, layout.CardTextWeight, bodyWidth - layout.ProblemIcon - layout.ProblemGap, "", 0}, ovSized{}, ovSized{}
	case sessionCardProblemMore:
		return ovSized{block.Text, 12, 0, bodyWidth, "", 0}, ovSized{}, ovSized{}
	case sessionCardSource:
		return ovSized{block.Text, 13, 0, bodyWidth, font, 0}, ovSized{}, ovSized{}
	case sessionCardBubble:
		inner := float32(width - (layout.AnswerW - layout.BubbleW) - 2*layout.BubblePadX)
		text = ovSized{block.Text, layout.BubbleTextSize, readingWeight(font, 500), inner, font, 0}
		if block.Long {
			text.size = layout.CardLongSize
		}
		if block.Title != "" {
			title = ovSized{block.Title, layout.BubbleTitleSize, 600, 0, "", 0}
			if !dark && !block.User {
				// note (luojiaxuan): The light face's answer has a title, not a label.
				title.size, title.weight = layout.CardTitleSize, 700
			}
		}
		if block.Quote != "" {
			quote = ovSized{block.Quote, quoteSize, 0, inner, font, 0}
		}
		return text, title, quote
	default:
		if block.Long {
			// CardLongPadX and CardLongPadR rather than the card's own.
			return ovSized{block.Text, layout.CardLongSize, readingWeight(font, layout.CardTextWeight), float32(width + resultCloseSpace - layout.CardLongPadX - layout.CardLongPadR), font, 0}, ovSized{}, ovSized{}
		}
		return ovSized{block.Text, layout.CardTextSize, readingWeight(font, layout.CardTextWeight), bodyWidth, font, 0}, ovSized{}, ovSized{}
	}
}

func sessionCardBlockGap(block sessionCardBlock, index int) float32 {
	switch block.Kind {
	case sessionCardBubble:
		if index > 0 {
			return layout.BubbleGap
		}
	case sessionCardProblemMore:
		return 4
	case sessionCardSource:
		return 10
	}
	return 0
}
