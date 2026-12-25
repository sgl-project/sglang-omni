package main

// The answer card's widget tree, drawn from its cached DTO and UI-local state.

import (
	"fmt"
	"math"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func overlayCard(context *ui.Context, state *sessionOverlayViewState, layoutState sessionOverlayLayout, actions sessionOverlayActions, local sessionOverlayLocal, animation sessionOverlayAnimation, onMeasured func([]sessionOverlayMeasurement)) {
	card := state.Card
	if card == nil {
		return
	}
	messageHeight := 0
	if card.Message != "" {
		messageHeight = layout.CardMsgGap + layout.CardMsgH
	}
	bodyHeight := float32(max(layoutState.Height-layout.CardChrome-sessionCardSessionsHeight(card)-sessionCardAttachmentHeight(card)-messageHeight, 0))
	ui.Column(context).Fill().Padding(layout.CardPadTop-layout.Border, layout.CardPadX-layout.Border, layout.CardPadY-layout.Border).DragWindow().Children(func() {
		ui.Row(context).Height(layout.CardHeadH).Shrink(0).Gap(layout.CardHeadGap).AlignItems(ui.Center).Children(func() {
			cardHeader(context, card, layoutState.Top, actions, local, animation)
		})
		if !sessionRow(context, card.Sessions, layout.CardSessionsH+layout.CardRuleTop+1-sessionChipH, actions, local.Card) {
			ui.Box(context).Height(1).Shrink(0).Margin(layout.CardRuleTop, 0, 0, 0).Background(ovCardRule(context))
		}
		cardAttachView(context, card, local)
		cardBody(context, state.SessionID, card, bodyHeight, layoutState.Width, layoutState.CardScrolls, layoutState.Alpha, layoutState.ReadingFont, actions, local, onMeasured)
		if card.Message != "" {
			ui.Row(context).Height(layout.CardMsgH).Shrink(0).Margin(layout.CardMsgGap, 0, 0, 0).Gap(6).AlignItems(ui.Center).Children(func() {
				icon, color := icons.InfoCircle, ovText2(context)
				if card.Failed {
					icon, color = icons.DangerCircle, tok(context.Theme()).Danger
				}
				ui.Icon(context, icon.Linear).Size(12, 12).TextColor(color).Shrink(0)
				cardNote(context, card.Message).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1).Tooltip(card.Message)
			})
		}
		cardResizeEdges(context, actions.resizeCard, actions.endCardResize, &local.Overlay.cardResizing)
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

func cardResizeEdges(context *ui.Context, resize func(edges uint8, dx, dy float32), end func(), resizing *bool) {
	held := false
	for index, handle := range cardResizeHandles {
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
		ui.Icon(context, icon.Linear).Size(14, 14).TextColor(ovText2(context)).Shrink(0)
		cardNote(context, label).SingleLine().Shrink(0)
	})
}

func cardHeader(context *ui.Context, card *sessionCardViewState, top bool, actions sessionOverlayActions, local sessionOverlayLocal, animation sessionOverlayAnimation) {
	icon := icons.VoxtAnswer
	if card.Conversation {
		icon = icons.VoxtTranscribe
	}
	cardMark(context, icon, sessionCardKindLabel(card.Kind), ovCardIconA(card))
	if card.Conversation {
		cardWave(context, card.Levels[:], animation.Wave, card.Recording, card.Heard, animation.Motion, animation.Phase)
		ui.Spacer(context)
		if ovLight(context) && (card.CanStopAnswer || card.CanUseTranscript || card.CanStop || card.CanFollowUp || card.CanRetry) {
			// note (luojiaxuan): The light face parts what was heard from what to do next.
			ui.Box(context).Size(1, layout.CardIcon).Shrink(0).Background(ovCardRule(context))
		}
	} else {
		if !sessionCardLanguageCapsule(card) {
			cardTitle(context, card.Title).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1)
		}
		if card.Busy {
			busy := i18n.T("Translating…")
			switch {
			case card.Writing && card.Kind == "transcribe":
				busy = i18n.T("Cleaning up…")
			case card.Writing && card.Kind == "rewrite":
				busy = i18n.T("Writing…")
			}
			ui.Icon(context, icons.VoxtSpinner.Linear).Size(12, 12).TextColor(ovInk(context, 0.88)).Shrink(0).
				Rotate(float32(math.Mod(animation.Phase*400, 360))).Label(busy)
		}
		ui.Box(context).Grow(1).MinWidth(0)
	}
	if sessionCardLanguageCapsule(card) {
		cardLanguage(context, card, actions, local, top)
	}
	switch {
	case card.CanStopAnswer:
		if cardPrimary(context.Key("ov-card-stop-answer"), i18n.T("Stop"), i18n.T("Stop writing and keep the text so far"), true) {
			actions.stopLLM()
		}
	case card.CanUseTranscript:
		if cardPrimary(context.Key("ov-card-use-transcript"), i18n.T("Use transcript"), "", true) {
			actions.skipLLM()
		}
	case card.CanStop:
		if cardPrimary(context.Key("ov-card-stop"), i18n.T("Done"), i18n.T("Stop recording the follow-up"), true) {
			actions.stopSession()
		}
	case card.CanFollowUp:
		if cardPrimary(context.Key("ov-card-continue"), i18n.T("Continue"), card.FollowTooltip, true) {
			actions.followUpAnswer("")
		}
	case card.CanRetry:
		if cardPrimary(context.Key("ov-card-retry"), i18n.T("Try again"), "", true) {
			actions.retryAnswer("")
		}
	}
	if card.CanTask && cardIconButton(context.Key("ov-card-task"), i18n.T("Hand to DeepSeek Harness"), i18n.T("Do this as a task in DeepSeek Harness"), tasksIcon, true) {
		actions.answerToTask()
	}
	if card.ShowThinking && cardIconButton(context.Key("ov-card-think"), i18n.T("Thinking level"), card.ThinkingLabel, icons.Tuning2, card.CanThink) {
		actions.toggleThinkMenu()
	}
	if !card.Failed && !card.Empty {
		cardInsertCopy(context, card, actions)
	}
	if cardIconButton(context.Key("ov-card-close"), i18n.T("Close"), "", icons.Close, true) {
		actions.closeAnswer()
	}
}

// cardInsertCopy are the answer's Insert and Copy buttons (the answer
// card's header, and the Rewrite card's); over a read-only selection only
// Copy, the main action there.
func cardInsertCopy(context *ui.Context, card *sessionCardViewState, actions sessionOverlayActions) {
	if !card.ReadOnly {
		insert := i18n.T("Insert")
		if card.Replace {
			insert = i18n.T("Replace")
		}
		if cardIconButton(context.Key("ov-card-insert"), insert, card.InsertTooltip, icons.Pen, card.CanInsert) {
			actions.insertAnswer()
		}
	}
	copyIcon, copyLabel, copyTip := icons.Copy, i18n.T("Copy"), card.CopyTooltip
	if card.Copied {
		copyIcon, copyLabel, copyTip = icons.CopyCheck, i18n.T("Copied"), i18n.T("Copied")
	}
	if copyTip == "" {
		copyTip = copyLabel
	}
	if cardIconButton(context.Key("ov-card-copy"), copyLabel, copyTip, copyIcon, card.CanCopy) {
		actions.copyAnswer()
	}
}

func sessionCardKindLabel(kind string) string {
	switch kind {
	case "translate":
		return i18n.T("Translate")
	case "rewrite":
		return i18n.T("Rewrite")
	}
	return i18n.T("Transcribe")
}

func ovCardIconA(card *sessionCardViewState) float32 {
	if card.Conversation {
		return 0.92
	}
	return 1
}

func sessionCardLanguageCapsule(card *sessionCardViewState) bool {
	return card.Kind == "translate" && !card.Failed
}

// cardWave draws a conversation's waveform in the card's header: the
// waveform's bars at 84 % by 82 %, gliding as the pill's do (glide, the
// bars at a time; nil: the levels' own); still, quiet heights until the
// first audio.
func cardWave(context *ui.Context, levels []float64, glide func(time.Time) layout.Wave, recording, heard, motion bool, phase float64) {
	mark := tok(context.Theme()).OverlayMark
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

func cardBody(context *ui.Context, sessionID string, card *sessionCardViewState, bodyHeight float32, width int, scrolls bool, faceAlpha float32, font string, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	if cardInputOriginal(context, card, local, bodyHeight, font) {
		return
	}
	if !card.Conversation && !card.Failed && bodyHeight > 0 && sessionCardBlockCount(card) > 0 {
		block := sessionCardBlockAt(card, 0)
		request := newSessionOverlayPreviewRequest(context, sessionID, card, block, -1, ovCardText(context), bodyHeight, width, font)
		// The page is as translucent as the card's face, over the same
		// material: an opaque page drew a darker box (#3836 feedback).
		request.background = tok(context.Theme()).OverlayFace.Alpha(faceAlpha)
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
				cardBlockView(context.Key(index), sessionID, card, sessionCardBlockAt(card, index), index, width, font, actions, local, onMeasured)
			}
		})
	}
	if !scrolls && sessionCardGrowing(card) {
		// While an answer is written the card grows to it until the
		// screen's room runs out (overlay_size.go): text past a body with
		// room is a frame the card has not grown to yet. The body clips it
		// there instead of scrolling, which flashed the scroll bar under
		// the pointer and, following the end, moved the text a line up and
		// back each time the card grew (#3836 feedback). A finished answer
		// scrolls: clipped, its last line was out of reach (wall 176).
		scroll.X, scroll.Y, scroll.MaxX, scroll.MaxY = 0, 0, 0, 0
		ui.Column(context.Key("ov-card-clip")).Height(bodyHeight).Shrink(0).Margin(layout.CardRuleGap, -layout.CardInset, 0, 0).ClipY().Children(blocks)
		return
	}
	body := ui.Scroll(context.Key("ov-card-body")).Height(bodyHeight).Shrink(0).Margin(layout.CardRuleGap, -layout.CardInset, 0, 0).TrackScroll(scroll).Children(blocks)
	// MyGo draws a scroll bar only under the pointer or while dragged, so a
	// long translation looked cut off (#4930): the body shows its thumb
	// where MyGo's goes.
	// The layout sets MaxY after this build: build once more to place the
	// thumb whenever the text or the body changed, as a streaming answer does.
	n, last := sessionCardBlockCount(card), 0
	if n > 0 {
		last = len(sessionCardBlockAt(card, n-1).Text)
	}
	thumbKey := fmt.Sprintf("%s/%g/%d/%d", key, bodyHeight, n, last)
	if local.Overlay.cardThumbKey != thumbKey {
		local.Overlay.cardThumbKey = thumbKey
		context.AnimationFrame()
	}
	if top, height, ok := cardScrollThumb(bodyHeight, scroll.Y, scroll.MaxY); ok {
		width := float32(6) // MyGo's default scroll bar width
		ui.Box(context.Key("ov-card-thumb")).AttachTo(body, ui.AnchorTopRight, ui.AnchorTopRight).Top(top).Right(3).
			Size(width, height).Radius(width / 2).Background(context.Theme().Scrollbar)
	}
}

// cardScrollThumb is where the thumb of a body bodyHeight high, scrolled
// y of maxY, goes from its top, as MyGo places its own (scrollThumb).
func cardScrollThumb(bodyHeight, y, maxY float32) (top, height float32, ok bool) {
	inner := bodyHeight - 4
	if maxY <= 0 || inner <= 0 {
		return 0, 0, false
	}
	height = min(max(inner*bodyHeight/(bodyHeight+maxY), 24), inner)
	return 2 + max(0, min((inner-height)*y/maxY, inner-height)), height, true
}

func cardBlockView(context *ui.Context, sessionID string, card *sessionCardViewState, block sessionCardBlock, index, width int, font string, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	text, _, _ := sessionCardBlockText(block, width, !ovLight(context), font)
	gap := sessionCardBlockGap(block, index)
	switch {
	case block.Kind == sessionCardBubble:
		cardBubbleView(context, sessionID, card, block, index, gap, width, font, actions, local, onMeasured)
	case block.Markdown:
		cardMarkdown(context, local.Overlay, text, ovCardText(context), block.Live, onMeasured).Margin(gap, 0, 0, 0)
	case block.Kind == sessionCardProblem:
		ui.Row(context).Gap(layout.ProblemGap).AlignItems(ui.Start).Margin(gap, 0, 0, 0).Children(func() {
			ui.Icon(context, icons.DangerCircle.Bold).Size(layout.ProblemIcon, layout.ProblemIcon).TextColor(tok(context.Theme()).Danger).Shrink(0)
			ui.Text(context, text.text).FontSize(text.size).FontWeight(text.weight).TextColor(ovCardText(context)).Grow(1).MinWidth(0)
		})
	default:
		color := ovCardText(context)
		if block.Kind == sessionCardProblemMore || block.Kind == sessionCardSource {
			color = ovText2(context)
		}
		textView := readingFont(dictionaryText(context, text.text, block.Highlights).FontSize(text.size).TextColor(color).Margin(gap, 0, 0, 0), text.font)
		if text.weight != 0 {
			textView.FontWeight(text.weight)
		}
		if block.Selectable {
			textView.Selectable()
		}
	}
}

// cardBubbleView is a conversation's turn (Voxt's
// RewriteConversationBubble): the user's input fits its text on the right,
// up to 340 wide in the small card; an answer takes that width and, under
// the pointer, shows a Copy icon right of it, in the room the bubble
// leaves, so the icon never covers the text.
func cardBubbleView(context *ui.Context, sessionID string, card *sessionCardViewState, block sessionCardBlock, index int, gap float32, width int, font string, actions sessionOverlayActions, local sessionOverlayLocal, onMeasured func([]sessionOverlayMeasurement)) {
	light := ovLight(context)
	text, title, quote := sessionCardBlockText(block, width, !light, font)
	justify := ui.Start
	background, line := ovInk(context, 0.06), ovInk(context, 0.08)
	titleAlpha, textAlpha := float32(0.64), float32(0.92)
	if light {
		// note (luojiaxuan): The light face draws an answer as a white card under a dark title.
		background, line, titleAlpha = ui.RGB(255, 255, 255), ovInk(context, 0.07), 0.92
	}
	if block.User {
		justify, background, line, titleAlpha = ui.End, ovInk(context, 0.14), ovInk(context, 0.16), 0.7
		if light {
			// note (luojiaxuan): The light face tints what the user said with the accent.
			background, line = context.Theme().Accent.Alpha(0.14), ui.Transparent
		}
	}
	if block.Live {
		// An answer being written keeps its text's full strength (#4105).
		if block.User {
			textAlpha = 0.84
			if block.Preview {
				textAlpha = ovPreviewA(context)
			}
		} else {
			titleAlpha = 0.54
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
		gap = bubbleImageGap
	}
	row := ui.Row(context).Justify(justify).AlignItems(ui.Start).Gap(bubbleCopyGap).Margin(gap, 0, 0, 0)
	// The whole row, so the pointer can move from the answer to its Copy.
	hover := !block.User && !block.Live && row.Hovered()
	row.Children(func() {
		column := ui.Column(context.Key("bubble")).Width(text.wrap+2*layout.BubblePadX).Shrink(0).Padding(layout.BubblePadY-layout.Border, layout.BubblePadX-layout.Border).Gap(layout.BubbleTitleGap).
			Radius(layout.BubbleRadius).Background(background).Border(1, line)
		if light && !block.User {
			column.Shadow(0, 1, 4, 0, ui.RGBA(0, 0, 0, 0.06))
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
			if light && !block.User {
				// note (luojiaxuan): The page is the white answer card's, not the face's.
				request.background = background
			}
			switch {
			case !block.User && actions.overlayTranscriptResult(context.Key("preview"), request):
			case block.Markdown:
				cardMarkdown(context, local.Overlay, text, textColor, block.Live, onMeasured)
			default:
				textView := readingFont(ui.Text(context, block.Text).FontSize(layout.BubbleTextSize).FontWeight(text.weight).TextColor(textColor), text.font)
				if block.User {
					textView.TextAlign(ui.End)
				}
				if !block.Live {
					textView.Selectable()
				}
			}
			if block.Quote != "" {
				cardQuoteView(context, block, quote.size, text.wrap, quote.font, actions)
			}
		})
		if hover {
			bubbleCopyButton(context, block, local, actions)
		}
	})
}

// bubbleImages are the pictures a turn sent, over its bubble, as a chat
// shows them: the user sees what went before the answer comes.
func bubbleImages(context *ui.Context, images []int, local sessionOverlayLocal, gap float32) {
	ui.Row(context.Key("bubble-images")).Justify(ui.End).Gap(bubbleImageGap).Margin(gap, 0, 0, 0).Children(func() {
		for _, index := range images {
			if index < len(local.Overlay.cardPreviews) {
				preview := local.Overlay.cardPreviews[index]
				ui.Image(context.Key(index), preview.Image).Size(bubbleImageSize, bubbleImageSize).Fit(ui.Cover).Radius(6).Shrink(0).Label(preview.Label)
			}
		}
	})
}

const bubbleImageSize, bubbleImageGap = 56, 6

// bubbleCopyGap is the room between an answer bubble and its Copy icon.
const bubbleCopyGap = 6

// bubbleCopyButton is an answer bubble's Copy: an icon only, its name in
// the tooltip; a check while the answer is the one just copied.
func bubbleCopyButton(context *ui.Context, block sessionCardBlock, local sessionOverlayLocal, actions sessionOverlayActions) {
	label, icon := i18n.T("Copy"), icons.Copy
	if local.Overlay.bubbleCopied == block.Text {
		label, icon = i18n.T("Copied"), icons.CopyCheck
	}
	button := ui.ButtonBase(context.Key("copy")).Size(24, 24).Shrink(0).Radius(12).
		Background(ui.RGBA(0, 0, 0, 0.74)).Border(1, ui.RGBA(255, 255, 255, 0.12)).Label(label).Tooltip(label)
	if button.Children(func() {
		ui.Row(context).Grow(1).Justify(ui.Center).AlignItems(ui.Center).Children(func() {
			ui.Icon(context, icon.Linear).Size(13, 13).TextColor(ui.RGBA(255, 255, 255, 0.94))
		})
	}).Clicked() {
		actions.copyBubble(block)
	}
}

// cardQuoteView is a follow-up's selection under its instruction, as wide
// as the bubble's text.
func cardQuoteView(context *ui.Context, block sessionCardBlock, size, wrap float32, font string, actions sessionOverlayActions) {
	readingFont(ui.Text(context, block.Quote).FontSize(size).TextColor(ovInk(context, 0.64)).Width(wrap).Selectable(), font)
	if !block.Cut {
		return
	}
	label := i18n.T("Show all")
	if block.Open {
		label = i18n.T("Show less")
	}
	if ui.ButtonBase(context.Key("quote")).Height(quoteToggleH).Label(label).Children(func() {
		cardLabel(context, label, ovInk(context, 0.78)).SingleLine()
	}).Clicked() {
		actions.toggleQuote(block.Turn)
	}
}
