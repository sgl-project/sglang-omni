package main

import (
	"cmp"
	"math"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	meetingOvProblemH   = 42
	meetingOvCollapsedW = 400 + 2*layout.Pad
	meetingOvCollapsedH = layout.PillH + 2*layout.Pad
	meetingOvMaxFaceH   = 340
	meetingOvRowGap     = 8
	meetingOvMenuRowH   = 40
)

// note (luojiaxuan): A caption row: the speaker's name in a column meetingOvWhoW wide, a rule
// meetingOvRuleW wide, then the text, meetingOvWhoGap apart.
const (
	meetingOvTranslationSize = 16

	meetingOvWhoW    = 72
	meetingOvWhoSize = 12
	meetingOvWhoTop  = 2 // note (luojiaxuan): the name's baseline near the text's first line
	meetingOvWhoGap  = 8
	meetingOvRuleW   = 2
	// note (luojiaxuan): meetingOvTextIndent is the text's distance from the row's left edge.
	meetingOvTextIndent = meetingOvWhoW + meetingOvRuleW + 2*meetingOvWhoGap
)

// The question with a line under it ("Started by mistake?") is a card:
// an icon, two lines, and two buttons centred beside them. It is wider
// than the pill, for both lines and both buttons in English too.
const (
	meetingOvAskCardW  = 448 + 2*layout.Pad
	meetingOvAskCardH  = 64 + 2*layout.Pad
	meetingOvAskRadius = 16
	meetingOvAskPadX   = 14
	meetingOvAskBadge  = 30
	meetingOvAskBtnH   = 36
)

// End's question ("End this meeting?") is a small bubble out of the
// overlay, its End in line with the overlay's End, not a card over it
// (11-25, the user: End's question at End, and smaller): the window grows
// by meetingOvEndAskH for the bubble and its gap, the face where it was.
// The bubble opens below a face high on the screen and above a low one
// (meetingOverlayEndFrame).
const (
	meetingOvEndBubbleH    = 34
	meetingOvEndBtnH       = 24
	meetingOvEndBtnW       = 2 * meetingOvEndBtnH // the bubble's End, as meetingAskingButton's least width
	meetingOvEndBubblePadR = 5
	meetingOvEndRadius     = 10
	meetingOvEndGap        = 6
	meetingOvEndAskH       = meetingOvEndBubbleH + meetingOvEndGap
	meetingOvEndBubbleW    = 300
	meetingOvActionGap     = 2 // between the overlay's buttons
)

// meetingEndBubbleRight is how far the bubble's right edge sits in from the
// face's, its End in line with the overlay's End: right of that are
// Collapse and, on the card, More.
func meetingEndBubbleRight(expanded bool) float32 {
	padX, after := float32(layout.PillPadX), float32(1)
	if expanded {
		padX, after = layout.CardPadX, 2
	}
	endMid := padX + after*(layout.CardBtn+meetingOvActionGap) + layout.CardBtn/2
	return max(endMid-meetingOvEndBtnW/2-meetingOvEndBubblePadR, 0)
}

// meetingOverlayEndFrame places the window with End's bubble (open) or
// without it, the face where it was: at is the window now, which had the
// bubble (wasOpen) below the face (wasBelow) or above it. The bubble goes
// below a face in the top half of the screen, and above one in the bottom
// half (11-25, the user liked it so), or below when no room is above.
func meetingOverlayEndFrame(at, area mygo.Rectangle, width, height int, open, wasOpen, wasBelow bool) (mygo.Rectangle, bool) {
	face := at
	if wasOpen && at.Width > 0 {
		face.Height -= meetingOvEndAskH
		if !wasBelow {
			face.Y += meetingOvEndAskH
		}
	}
	faceH := height
	if open {
		faceH -= meetingOvEndAskH
	}
	frame := meetingOverlayFrame(face, area, width, faceH)
	if !open {
		return frame, false
	}
	below := frame.Y+frame.Height/2 <= area.Y+area.Height/2 || frame.Y-meetingOvEndAskH < area.Y-layout.Pad
	if !below {
		frame.Y -= meetingOvEndAskH
	}
	frame.Height += meetingOvEndAskH
	return frame, below
}

// meetingOvTargetRows of the languages show at once; the rest scroll.
const meetingOvTargetRows = 6

var meetingOvWidths = [3]int{520, 600, 760}

// Captions are a subtitle band: the text and a thin margin, controls above
// it on hover. Collapsed, the band is narrower, in smaller type.
const (
	captionPadX, captionPadY = 20, 8
	captionLineGap           = 2
	captionDefaultW          = 960
	captionCompactW          = 440 // the collapsed controls fit above the text
	captionMarkInset         = 10  // corner marks clear the band's rounded corner
	captionBarH              = layout.CardHeadH + 4*captionLineGap
	captionAbandonH          = 180 // Cancel meeting's dialog, its buttons in sight
)

// captionType is a band's type sizes and side margin; collapsed, the
// margin is the pill's, which its controls fit.
type captionType struct {
	source, translation float32
	padX                int
}

var (
	captionFull    = captionType{layout.CaptionSourceSize, layout.CaptionTranslationSize, captionPadX}
	captionCompact = captionType{16, 15, layout.PillPadX}
)

// meetingCaptionsShown: the face is a caption band, wide or collapsed.
func meetingCaptionsShown(state meetingOverlayViewState) bool {
	return state.Presenting && !state.ShowAsking && !state.ShowFinishing && (state.ShowExpanded || state.Collapsed)
}

// captionBandWidth is the band's text width and type: collapsed, or the
// width it was dragged to.
func captionBandWidth(state meetingOverlayViewState) (int, captionType) {
	if state.Collapsed {
		return captionCompactW, captionCompact
	}
	return cmp.Or(state.Frame.W, captionDefaultW), captionFull
}

// captionBandHeight fits the newest pair's lines as they wrap at width,
// shaped in the band's font: the band takes the same height for the same
// lines (an estimate counted a long line twice, 12-16).
func captionBandHeight(rows []meetingOverlayTranscriptRow, width int, size captionType, font string) int {
	text := float32(width - 2*size.padX)
	lines := func(s string, size float32, weight int) float32 {
		_, h := ui.ShapeText(s, ui.Font{Family: font, Size: size, Weight: weight}, text).Size()
		return h
	}
	var height float32
	if len(rows) == 0 {
		height = lines(i18n.T("Listening…"), layout.CardTextSize, 0)
	} else {
		row := rows[len(rows)-1]
		height = lines(row.Text, size.source, readingWeight(font, 600))
		if row.Translation != "" && row.Translation != row.Text {
			height += captionLineGap + lines(row.Translation, size.translation, 0)
		}
	}
	return int(math.Ceil(float64(height))) + 2*captionPadY
}

// captionHoverH is what hovering adds to the band: the controls, and a
// warning spelled out under the captions.
func captionHoverH(state meetingOverlayViewState) int {
	if !state.CaptionHover {
		return 0
	}
	if state.ProblemText != "" {
		return captionBarH + meetingOvProblemH
	}
	return captionBarH
}

const meetingOvChrome = layout.CardPadTop + layout.CardHeadH + layout.CardRuleTop + 1 + layout.CardRuleGap + layout.CardPadY

type meetingOverlayLayout struct {
	Width, Height int
	Collapsed     bool
}

type meetingOverlayModel struct {
	Layout        meetingOverlayLayout
	ProblemKey    string
	ShowBar       bool
	ShowExpanded  bool
	ShowAsking    bool
	AskingCard    bool
	ShowFinishing bool
	// Captions: the face is a caption band (meetingCaptionsShown).
	Captions bool
	// EndAsk: End's bubble shows, meetingOvEndAskH of the window's height.
	EndAsk bool
}

// meetingOverlayLayoutModel keeps all dimensions on the UI side.
func meetingOverlayLayoutModel(state meetingOverlayViewState, menu meetingMenu) meetingOverlayModel {
	asking, finishing := state.ShowAsking, state.ShowFinishing
	pill := state.Collapsed || asking || finishing
	model := meetingOverlayModel{
		Layout:        meetingOverlayLayout{Width: meetingOvCollapsedW, Height: meetingOvCollapsedH, Collapsed: state.Collapsed},
		ProblemKey:    state.ProblemKey,
		ShowBar:       state.ShowBar,
		ShowExpanded:  state.ShowExpanded,
		ShowAsking:    asking,
		AskingCard:    asking && state.AskingHint != "",
		ShowFinishing: finishing,
	}
	problem := state.ProblemText != "" && !asking && !finishing
	if meetingCaptionsShown(state) {
		model.Captions = true
		width, size := captionBandWidth(state)
		height := captionBandHeight(state.Rows, width, size, state.CaptionFont)
		if !state.Collapsed { // a dragged height holds, the captions centred in it
			height = max(height, state.Frame.H)
		}
		height += captionHoverH(state)
		if menu != meetingMenuNone && menu != meetingMenuEnd {
			height = captionBarH + menuHeight(menu, state) + 2*captionPadY
		}
		model.Layout.Width, model.Layout.Height = width+2*layout.Pad, height+2*layout.Pad
	} else if !pill {
		width := meetingOvWidths[min(max(state.CardSize, 0), len(meetingOvWidths)-1)]
		if state.Frame.W > 0 {
			width = state.Frame.W
		}
		width = max(width, meetingOvHeadW(state))
		body := meetingOverlayBodyHeight(state.Rows, width-2*layout.CardPadX-layout.CardInset)
		if menu != meetingMenuNone && menu != meetingMenuEnd {
			body = max(body, menuHeight(menu, state))
		}
		height := meetingOvChrome + body
		if problem {
			height += meetingOvProblemH
		}
		height = min(height, meetingOvMaxFaceH)
		if state.Frame.H > 0 { // a dragged height holds; the transcript scrolls in it
			height = state.Frame.H
			if menu != meetingMenuNone {
				height = max(height, meetingOvChrome+menuHeight(menu, state))
			}
		}
		model.Layout.Width, model.Layout.Height = width+2*layout.Pad, height+2*layout.Pad
	} else if problem {
		model.Layout.Height += meetingOvProblemH
	} else if model.AskingCard {
		model.Layout.Width, model.Layout.Height = meetingOvAskCardW, meetingOvAskCardH
	}
	if menu == meetingMenuEnd && !asking && !finishing {
		model.EndAsk = true
		model.Layout.Height += meetingOvEndAskH
		model.Layout.Width = max(model.Layout.Width, meetingOvEndBubbleW+int(meetingEndBubbleRight(model.ShowExpanded))+2*layout.Pad)
	}
	return model
}

// meetingOvHeadW is the width the card needs for its head's capsules to
// show their words whole (meetingOverlayBar's row): Live translation's two
// read "Li…" and "…" in the card's 520, beside the waves and the buttons.
func meetingOvHeadW(state meetingOverlayViewState) int {
	if !state.Live {
		return 0
	}
	const gap = layout.CardHeadGap
	// The icon, the time, the head's rule, and Pause, End, More and Collapse.
	width := float32(2*layout.CardPadX + layout.IconSlot + gap + 1 + gap + meetingTimeW + gap + 4*layout.CardBtn + 3*meetingOvActionGap)
	for _, label := range []string{state.ModeTitle, state.TargetTitle} {
		if label == "" {
			continue
		}
		// shortcut: guessText's estimate plus a fifth and one point for rounding, measure in the view (ovText) if a name still clips.
		text, _ := guessText(capsuleText(label))
		width += gap + min(1.2*text+1, layout.CardLangMaxW) + 2*10 + 6 + 10 // cardMenuCapsule's padding, gap and chevron
	}
	waves := float32(-8)
	for _, shown := range []bool{state.ShowMicrophone, state.ShowSystem} {
		if shown {
			waves += 8 + 12 + 4 + 0.6*layout.WaveW // meetingWave: its icon and its bars at 0.6
		}
	}
	if state.ShowMicrophone && state.ShowSystem {
		waves += 1 + 8 // the rule between them
	}
	return int(math.Ceil(float64(width + gap + max(waves, 0))))
}

func meetingOverlayBodyHeight(rows []meetingOverlayTranscriptRow, textWidth int) int {
	lineHeight := int(math.Ceil(layout.CardTextSize * 1.3))
	if len(rows) == 0 {
		return lineHeight
	}
	height := 0
	for index, row := range rows {
		if index > 0 {
			height += meetingOvRowGap
		}
		_, textHeight := guessText(ovSized{row.Text, layout.CardTextSize, layout.CardTextWeight, float32(textWidth - meetingOvTextIndent), ""})
		height += int(math.Ceil(float64(textHeight)))
		if row.Translation != "" {
			_, translationHeight := guessText(ovSized{row.Translation, meetingOvTranslationSize, 0, float32(textWidth - meetingOvTextIndent), ""})
			height += 2 + int(math.Ceil(float64(translationHeight)))
		}
	}
	return height
}

// meetingMenu is the local menu shown in place of the transcript.
type meetingMenu int

const (
	meetingMenuNone meetingMenu = iota
	meetingMenuMode
	meetingMenuMore
	meetingMenuTarget // the language live translation writes in
	// meetingMenuEnd is End's question: a bubble beside the face, not a
	// menu in place of the transcript (meetingOverlayLocalUI.endAsk).
	meetingMenuEnd
)

func menuHeight(menu meetingMenu, state meetingOverlayViewState) int {
	switch menu {
	case meetingMenuMode:
		return len(state.Modes)*meetingOvMenuRowH + 2*4
	case meetingMenuTarget:
		return (meetingOvTargetRows+1)*ovLangRowH + 1 + 2*4 // fixed action, rule and scrollable languages
	case meetingMenuMore:
		count := len(state.MoreItems)
		return count*30 + (count-1)*4
	default:
		return 0
	}
}

func meetingOverlayFrame(at, area mygo.Rectangle, width, height int) mygo.Rectangle {
	if at.Width == 0 {
		return mygo.Rectangle{X: area.X + (area.Width-width)/2, Y: area.Y + area.Height - height - 28, Width: width, Height: height}
	}
	x := at.X + (at.Width-width)/2 // it grows and shrinks about its centre
	x = max(min(x, area.X+area.Width-width+layout.Pad), area.X-layout.Pad)
	y := at.Y
	if at.Y+at.Height/2 > area.Y+area.Height/2 {
		y = at.Y + at.Height - height
	}
	y = max(min(y, area.Y+area.Height-height+layout.Pad), area.Y-layout.Pad)
	return mygo.Rectangle{X: x, Y: y, Width: width, Height: height}
}

func meetingOverlayFace(model meetingOverlayModel) (overlayMode, int) {
	mode := ovRecording
	if model.ShowExpanded || model.Captions { // a band of text has a card's corners
		mode = ovAnswer
	}
	if model.AskingCard {
		// A card's corners, not a pill's ends: the height that gives them.
		return mode, 2 * meetingOvAskRadius
	}
	height := model.Layout.Height - 2*layout.Pad
	if model.EndAsk {
		height -= meetingOvEndAskH // the bubble is not the face
	}
	return mode, height
}
