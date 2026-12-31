package main

// The answer card's widget tree, drawn from its cached DTO and UI-local state.

import (
	"math"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func overlayCard(context *ui.Context, state *sessionOverlayViewState, layoutState sessionOverlayLayout, actions sessionOverlayActions, local sessionOverlayLocal, animation sessionOverlayAnimation, hover bool, onMeasured func([]sessionOverlayMeasurement)) {
	card := state.Card
	if card == nil {
		return
	}
	local.Card.selection = ""
	messageHeight := 0
	if card.Message != "" {
		messageHeight = layout.CardMsgGap + layout.CardMsgH
	}
	bodyHeight := float32(max(layoutState.Height-layout.CardChrome-sessionCardSessionsHeight(card)-sessionCardAttachmentHeight(card)-cardSourceHeight(card)-messageHeight, 0))
	padX := float32(layout.CardPadX)
	if card.Long && !card.Conversation {
		padX = layout.CardLongPadX
	}
	ui.Column(context).Fill().Padding(layout.CardPadTop-layout.Border, padX-layout.Border, layout.CardPadY-layout.Border).DragWindow().ContextMenu(placeMenu(actions.resetVoicePlace)).Children(func() {
		sessionRow(context, card.Sessions, layout.CardSessionsH-sessionChipH, actions, local.Card, nil)
		cardAttachView(context, card, local)
		cardSource(context, card, layoutState.ReadingFont, &local.Overlay.sourceScroll, actions)
		cardBody(context, state.SessionID, card, bodyHeight, padX, layoutState, animation.Motion, actions, local, onMeasured)
		if card.Message != "" {
			ui.Row(context).Height(layout.CardMsgH).Shrink(0).Margin(layout.CardMsgGap, 0, 0, 0).Gap(6).AlignItems(ui.Center).Children(func() {
				// A failure's note is amber, not red.
				icon, color := icons.InfoCircle, tok(context.Theme()).Text2
				if card.Failed {
					icon, color = icons.DangerTriangle, tok(context.Theme()).Warning
				}
				ui.Icon(context, icon.Linear).Size(12, 12).TextColor(color).Shrink(0)
				cardNote(context, card.Message).SingleLine().Ellipsis("…").MinWidth(0).Grow(1).Shrink(1).Tooltip(card.Message)
				if card.NoticeActionLabel != "" && cardCapsule(context.Key("card-notice"), card.NoticeActionLabel, true) {
					actions.noticeAction(card.NoticeAction)
				}
			})
		}
		cardFooter(context, card, hover, actions, local, layoutState.Top)
		ui.Box(context.Key("result-close")).Absolute().Right(7).Top(7).Children(func() {
			if voiceIconButton(context.Key("ov-card-close"), i18n.T("Close"), withKeys(i18n.T("Close"), "Esc"), icons.Close, true) {
				actions.closeAnswer()
			}
		})
		cardLine(context, card, float32(layoutState.Width-2*layout.CardPadX), animation)
		cardResizeEdges(context, cardEdgesAll, actions.resizeCard, actions.endCardResize, &local.Overlay.cardResizing)
	})
}

// The card's resize handles: an edge's band, and a corner's square
// holding two edges (wall 145). A drag anywhere else moves the card.
const cardEdgeBand, cardCornerSide = 6, 14

var cardResizeHandles = [...]struct {
	edges  uint8
	cursor ui.Cursor
}{
	{cardEdgeLeft, ui.CursorResizeEW}, {cardEdgeRight, ui.CursorResizeEW},
	{cardEdgeTop, ui.CursorResizeNS}, {cardEdgeBottom, ui.CursorResizeNS},
	{cardEdgeLeft | cardEdgeTop, ui.CursorResizeNWSE}, {cardEdgeRight | cardEdgeBottom, ui.CursorResizeNWSE},
	{cardEdgeRight | cardEdgeTop, ui.CursorResizeNESW}, {cardEdgeLeft | cardEdgeBottom, ui.CursorResizeNESW},
}

func cardResizeEdges(context *ui.Context, edges uint8, resize func(edges uint8, dx, dy float32), end func(), resizing *bool) {
	held := false
	for index, handle := range cardResizeHandles {
		if handle.edges&^edges != 0 {
			continue
		}
		box := ui.Box(context.Key("ov-card-resize").Key(index)).Absolute().Cursor(handle.cursor).Label(i18n.T("Resize the card"))
		horizontal, vertical := handle.edges&(cardEdgeLeft|cardEdgeRight) != 0, handle.edges&(cardEdgeTop|cardEdgeBottom) != 0
		switch {
		case horizontal && vertical:
			box = box.Size(cardCornerSide, cardCornerSide)
		case horizontal:
			box = box.Width(cardEdgeBand).Top(cardCornerSide).Bottom(cardCornerSide)
		default:
			box = box.Height(cardEdgeBand).Left(cardCornerSide).Right(cardCornerSide)
		}
		if handle.edges&cardEdgeLeft != 0 {
			box = box.Left(-layout.Border)
		}
		if handle.edges&cardEdgeRight != 0 {
			box = box.Right(-layout.Border)
		}
		if handle.edges&cardEdgeTop != 0 {
			box = box.Top(-layout.Border)
		}
		if handle.edges&cardEdgeBottom != 0 {
			box = box.Bottom(-layout.Border)
		}
		if dx, dy, pressed := box.Dragged(); pressed {
			held = true
			resize(handle.edges, dx, dy)
		}
	}
	if *resizing && !held {
		end()
	}
	*resizing = held
}

// cardAttachView says which picture went to the language model.
func cardAttachView(context *ui.Context, card *sessionCardViewState, local sessionOverlayLocal) {
	if card.InputCount > 0 && len(local.Overlay.cardPreviews) > 0 {
		cardInputChips(context, local)
		return
	}
	thumbnails := local.Overlay.cardThumbs
	if card.Attachment == "box" && len(thumbnails) > 0 {
		ui.Row(context).Height(layout.CardAttachThumb).Shrink(0).Margin(layout.CardAttachH-layout.CardAttachThumb, 0, 0, 0).Gap(6).AlignItems(ui.Center).Label(i18n.T("Images sent with the instruction")).Children(func() {
			for index, bitmap := range thumbnails {
				if bitmap != nil {
					ui.Image(context.Key(index), bitmap).Size(layout.CardAttachThumb, layout.CardAttachThumb).Fit(ui.Cover).Radius(4).Shrink(0)
				}
			}
		})
		return
	}
	var label string
	var icon icons.Icon
	switch card.Attachment {
	case "clipboard":
		label, icon = i18n.T("Copied image"), icons.ClipboardList
	case "window":
		label, icon = i18n.T("Screenshot"), icons.WindowFrame
	}
	if label == "" {
		return
	}
	ui.Row(context).Height(layout.CardAttachThumb).Shrink(0).Margin(layout.CardAttachH-layout.CardAttachThumb, 0, 0, 0).Gap(6).AlignItems(ui.Center).Label(label).Children(func() {
		ui.Icon(context, icon.Linear).Size(14, 14).TextColor(tok(context.Theme()).Text2).Shrink(0)
		cardNote(context, label).SingleLine().Shrink(0)
	})
}

func sessionCardLanguageCapsule(card *sessionCardViewState) bool {
	return card.Kind == "translate" && !card.Failed
}

// cardWave draws a conversation's waveform in the card's header: the
// waveform's bars at 84 % by 82 %, gliding as the pill's do (glide, the
// bars at a time; nil: the levels' own); still, quiet heights until the
// first audio.
func cardWave(context *ui.Context, levels []float64, glide func(time.Time) layout.Wave, recording, heard, motion bool, phase float64) {
	mark := tok(context.Theme()).AccentInk
	const scaleX, scaleY = 0.84, 0.82
	quiet := [...]float32{3.2, 3.9, 4.6, 5.1, 4.2, 3.5, 4.4, 4.9}
	live := recording && heard
	if !live {
		glide = nil
	}
	wave := newWaveDraw(context, levels, glide, phase)
	light := ovLight(context)
	ui.Box(context.Key("ov-card-wave")).Width(layout.CardWaveW).Height(layout.CardIcon).Shrink(0).Label(i18n.T("Input level")).Draw(func(p *ui.Painter, r ui.Rect) {
		bars, phase := wave.at(p)
		for index, level := range bars {
			height := quiet[index%len(quiet)] * scaleY
			if live {
				height = (layout.WaveBarMinH + (layout.WaveBarMaxH-layout.WaveBarMinH)*float32(level)) * scaleY
				if motion {
					height += float32(layout.WaveIdle(index, level, phase)) * scaleY
				}
			}
			x := r.X + float32(index)*(layout.WaveBarW+layout.WaveBarGap)*scaleX
			bar := ui.Rect{X: x, Y: r.Y + (r.H-height)/2, W: layout.WaveBarW * scaleX, H: height}
			fill := ui.LinearGradient{From: mark.Alpha(0.98), To: mark.Alpha(0.8), Angle: 180}
			if light {
				lightBar(p, bar, fill, index, len(bars))
				continue
			}
			p.FillGradient(bar, fill, layout.WaveBarR)
		}
	})
}

func cardBody(context *ui.Context, sessionID string, card *sessionCardViewState, bodyHeight, padX float32, layoutState sessionOverlayLayout, motion bool, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	width, scrolls, font := layoutState.Width-resultCloseSpace, layoutState.CardScrolls, layoutState.ReadingFont
	if cardInputOriginal(context, card, local, bodyHeight, font) {
		return
	}
	if !card.Conversation && !card.Failed && !local.Card.editing && bodyHeight > 0 && sessionCardBlockCount(card) > 0 {
		block := sessionCardBlockAt(card, 0)
		request := newSessionOverlayPreviewRequest(context, sessionID, card, block, -1, ovCardText(context), bodyHeight, width, font)
		// The page is as translucent as the card's face, over the same
		// material: an opaque page drew a darker box (#3836 feedback).
		request.background = voiceFaceFill(context.Theme(), layoutState.Alpha)
		if actions.overlayTranscriptResult(context.Key("ov-transcript"), request) {
			return
		}
	}
	scroll := &local.Overlay.cardScroll
	key := card.ID + "/" + sessionID
	if card.Writing && card.ID == "" {
		key = "/" + sessionID
	}
	if card.Conversation {
		key = card.ID + "/conversation"
	}
	follow := card.Conversation || card.Writing
	if key != local.Overlay.cardScrollKey {
		local.Overlay.cardScrollKey = key
		scroll.X, scroll.Y = 0, 0
		if follow {
			scroll.Y = math.MaxFloat32
		}
	} else if follow && scroll.Y >= scroll.MaxY-2 {
		scroll.Y = math.MaxFloat32
	}
	blocks := func() {
		// The scroller's room is in the card's padding, right of the text.
		column := ui.Column(context).Padding(0, layout.CardInset, 0, 0).Shrink(0)
		if layoutState.Moving { // the text keeps its place under a face on its way to its width
			column.Width(float32(layoutState.Width+layout.CardInset) - padX - layout.CardLongPadR)
		}
		if onMeasured != nil {
			// The card grows to its text as drawn: a block's measured
			// height fell short of a translation with emoji and the card
			// cut its last line off (wall 176).
			content := cardContentKey(card, width, !ovLight(context), font)
			column.Draw(func(_ *ui.Painter, rect ui.Rect) {
				onMeasured([]sessionOverlayMeasurement{{Key: content, Width: rect.W, Height: rect.H}})
			})
		}
		column.Children(func() {
			for index := 0; index < sessionCardBlockCount(card); index++ {
				cardBlockView(context.Key(index), sessionID, card, sessionCardBlockAt(card, index), index, width, font, motion, actions, local, onMeasured)
			}
		})
	}
	marginRight := layout.CardLongPadR - layout.CardInset - padX
	left := func(ui.Rect) float32 { return scroll.MaxY - scroll.Y }
	if opening := layoutState.Moving && !sessionCardGrowing(card); opening || !scrolls && sessionCardGrowing(card) {
		// While an answer is written the card grows to it until the
		// screen's room runs out (overlay_size.go): text past a body with
		// room is a frame the card has not grown to yet. The body clips it
		// there instead of scrolling, which flashed the scroll bar under
		// the pointer and, following the end, moved the text a line up and
		// back each time the card grew (#3836 feedback). A finished answer
		// scrolls: clipped, its last line was out of reach (wall 176).
		scroll.X, scroll.Y, scroll.MaxX, scroll.MaxY = 0, 0, 0, 0
		clip := ui.Column(context.Key("ov-card-clip")).Height(bodyHeight).Shrink(0).Margin(0, marginRight, 0, 0).Clip().Children(blocks)
		if opening && scrolls {
			cardFade(context, clip, layoutState.Alpha, func(ui.Rect) float32 { return bodyHeight })
		}
		return
	}
	body := ui.Scroll(context.Key("ov-card-body")).Height(bodyHeight).Shrink(0).Margin(0, marginRight, 0, 0).TrackScroll(scroll).Children(blocks)
	cardFade(context, body, layoutState.Alpha, left)
}

func cardBlockView(context *ui.Context, sessionID string, card *sessionCardViewState, block sessionCardBlock, index, width int, font string, motion bool, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	text, _, _ := sessionCardBlockText(block, width, !ovLight(context), font)
	gap := sessionCardBlockGap(block, index)
	switch {
	case block.Kind == sessionCardBubble:
		cardBubbleView(context, sessionID, card, block, index, gap, width, font, actions, local, onMeasured)
	case block.Markdown:
		cardAnswerText(context, card, block, index, text.size, text.font, actions, local, func() ui.Element {
			return cardMarkdown(context, local.Overlay, text, ovCardText(context), block.Live, onMeasured).Margin(gap, 0, 0, 0)
		})
	case block.Kind == sessionCardProblem:
		ui.Row(context).Gap(layout.ProblemGap).AlignItems(ui.Start).Margin(gap, 0, 0, 0).Children(func() {
			ui.Icon(context, icons.DangerTriangle.Bold).Size(layout.ProblemIcon, layout.ProblemIcon).TextColor(tok(context.Theme()).Warning).Shrink(0)
			ui.Text(context, text.text).FontSize(text.size).FontWeight(text.weight).TextColor(ovCardText(context)).Grow(1).MinWidth(0)
		})
	default:
		color := ovCardText(context)
		if block.Kind == sessionCardProblemMore || block.Kind == sessionCardSource {
			color = tok(context.Theme()).Text2
		}
		cardAnswerText(context, card, block, index, text.size, text.font, actions, local, func() ui.Element {
			if block.Long {
				view := cardParagraphs(context, &local.Overlay.face, text, block.Highlights, color, block.Selectable, motion)
				if onMeasured != nil {
					view.Draw(func(_ *ui.Painter, rect ui.Rect) {
						onMeasured([]sessionOverlayMeasurement{{Key: text, Width: rect.W, Height: rect.H}})
					})
				}
				return view
			}
			textView := readingFont(dictionaryText(context, text.text, block.Highlights).FontSize(text.size).TextColor(color).Margin(gap, 0, 0, 0), text.font)
			if text.weight != 0 {
				textView.FontWeight(text.weight)
			}
			if block.Selectable {
				textView.Selectable()
			}
			return textView
		})
	}
}

// cardBubbleView is a conversation's turn (Voxt's
// RewriteConversationBubble): the user's input fits its text on the right,
// up to 340 wide in the small card; an answer takes that width. The card's
// one Copy is under the last answer.
func cardBubbleView(context *ui.Context, sessionID string, card *sessionCardViewState, block sessionCardBlock, index int, gap float32, width int, font string, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	light := ovLight(context)
	text, title, quote := sessionCardBlockText(block, width, !light, font)
	justify := ui.Start
	// An answer is plain text from the card's edge; what the user said is
	// in a neutral bubble at the right.
	k := tok(context.Theme())
	background := ui.Transparent
	titleAlpha, textAlpha := float32(0.50), float32(0.88)
	if light {
		titleAlpha = 0.88
	}
	if block.User {
		justify, background, titleAlpha = ui.End, k.Fill, 0.7
	}
	if block.Live {
		// An answer being written keeps its text's full strength (#4105).
		if block.User {
			if block.Preview {
				textAlpha = ovPreviewAlpha
			}
		} else {
			titleAlpha = 0.50
		}
	}
	if block.User {
		textWidth, _ := context.MeasureText(0, text.span())
		titleWidth, _ := context.MeasureText(0, title.span())
		quoteWidth, _ := context.MeasureText(0, quote.span())
		text.wrap = layout.BubbleTextWidth(textWidth, titleWidth, quoteWidth, text.wrap)
	}
	if block.User && len(block.Images) > 0 {
		bubbleImages(context, block.Images, local, gap)
		if gap = bubbleImageGap; block.Text == "" && block.Quote == "" {
			return // only files went
		}
	}
	row := ui.Row(context).Justify(justify).AlignItems(ui.Start).Margin(gap, 0, 0, 0)
	row.Children(func() {
		column := ui.Column(context.Key("bubble")).Width(text.wrap+2*layout.BubblePadX).Shrink(0).Padding(layout.BubblePadY-layout.Border, layout.BubblePadX-layout.Border).Gap(layout.BubbleTitleGap).
			Radius(layout.BubbleRadius).Background(background).Border(1, ui.Transparent)
		if !block.User {
			column.Margin(0, 0, 0, -layout.BubblePadX)
		}
		if block.User {
			column.AlignItems(ui.End)
		}
		column.Children(func() {
			if block.Title != "" {
				ui.Text(context, block.Title).FontSize(title.size).FontWeight(title.weight).TextColor(ovInk(context, titleAlpha)).SingleLine().Ellipsis("…").MaxWidth(text.wrap)
			}
			textColor := ovInk(context, textAlpha)
			request := newSessionOverlayPreviewRequest(context, sessionID, card, block, index, textColor, 0, width, font)
			if !block.User {
				// The page is the answer bubble's, not the face's.
				request.background = voiceFaceFill(context.Theme(), 1)
			}
			switch {
			case !block.User && !local.Card.editing && actions.overlayTranscriptResult(context.Key("preview"), request):
			case block.Markdown:
				cardAnswerText(context, card, block, index, text.size, text.font, actions, local, func() ui.Element {
					return cardMarkdown(context, local.Overlay, text, textColor, block.Live, onMeasured)
				})
			default:
				cardAnswerText(context, card, block, index, layout.BubbleTextSize, text.font, actions, local, func() ui.Element {
					textView := readingFont(ui.Text(context, block.Text).FontSize(layout.BubbleTextSize).FontWeight(text.weight).TextColor(textColor), text.font)
					if block.User {
						textView.TextAlign(ui.End)
					}
					if !block.Live {
						textView.Selectable()
					}
					return textView
				})
			}
			if block.Quote != "" {
				cardQuoteView(context, block, quote.size, text.wrap, quote.font, actions)
			}
		})
	})
}

// bubbleImages are the pictures and files a turn sent, over its bubble, as a chat
// shows them: the user sees what went before the answer comes.
func bubbleImages(context *ui.Context, images []int, local sessionOverlayLocal, gap float32) {
	ui.Row(context.Key("bubble-images")).Wrap().Justify(ui.End).Gap(bubbleImageGap).Margin(gap, 0, 0, 0).Children(func() {
		for _, index := range images {
			if index < len(local.Overlay.cardPreviews) {
				preview := local.Overlay.cardPreviews[index]
				if preview.File != nil {
					k := tok(context.Theme())
					ui.Row(context.Key(index)).Width(boxFileCardW).Height(bubbleImageSize).Shrink(0).Radius(8).Background(k.Pop).Border(hairline, k.PopLine).Padding(0, 10).
						Children(func() { boxFileFace(context, *preview.File) })
					continue
				}
				ui.Image(context.Key(index), preview.Image).Size(bubbleImageSize, bubbleImageSize).Fit(ui.Cover).Radius(6).Shrink(0).Label(preview.Label)
			}
		}
	})
}

const bubbleImageSize, bubbleImageGap = 56, 6

// cardQuoteView is a follow-up's selection under its instruction, as wide
// as the bubble's text.
func cardQuoteView(context *ui.Context, block sessionCardBlock, size, wrap float32, font string, actions sessionOverlayActions) {
	readingFont(ui.Text(context, block.Quote).FontSize(size).TextColor(ovInk(context, 0.50)).Width(wrap).Selectable(), font)
	if !block.Cut {
		return
	}
	label := i18n.T("Show all")
	if block.Open {
		label = i18n.T("Show less")
	}
	if ui.ButtonBase(context.Key("quote")).Height(quoteToggleH).Label(label).Children(func() {
		cardLabel(context, label, ovInk(context, 0.70)).SingleLine()
	}).Clicked() {
		actions.toggleQuote(block.Turn)
	}
}
