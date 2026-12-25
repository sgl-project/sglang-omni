package main

import (
	"math"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The card's sizes, in points.
const (
	meetingCardW       = 400
	meetingStripW      = 860
	meetingMemoW       = 300 // a voice memo under the pointer
	meetingCardRadius  = 14
	meetingPillRadius  = 20 // of a row alone, whose ends are then round
	meetingStripRadius = 12
	meetingCardRowH    = 36
	meetingCardMaxH    = 420

	meetingCardPadX   = 14
	meetingCardGap    = 8 // between lines
	meetingCardTitleH = 18
	meetingCardLineH  = 19.5 // 13 pt at 1.5
	meetingCardSubH   = 17   // 12 pt
	meetingCardBtnH   = 24
	meetingCardAskGap = 10

	meetingMemoPadX = 16
	meetingMemoGap  = 4 // between its lines

	meetingCardBarW   = 3 // the speaker's colour, left of a line
	meetingCardBarGap = 9

	meetingCaptionPadX   = 28
	meetingCaptionUp     = 8 // into the row, whose middle is empty
	meetingCaptionLineH  = 30
	meetingCaptionSubH   = 23
	meetingCaptionBottom = 18

	meetingCardIconW  = 28
	meetingCardRowGap = 6
	meetingWaveBars   = 12
	meetingWaveW      = meetingWaveBars*2 + (meetingWaveBars-1)*2

	meetingMenuPad      = 5
	meetingMenuRowH     = 22
	meetingMenuHintRowH = 45
	meetingMenuRuleH    = 1 + 2*meetingMenuPad
	meetingMenuGap      = 2 // between the menu and the card
	meetingMenuMaxH     = 420
	meetingMenuMaxW     = 360
	meetingMenuIconW    = 16 + 8
)

// Where the card first shows: its right edge from the screen's, its bottom from the screen's, over the Dock.
const (
	meetingCardRight  = 16
	meetingCardBottom = 52
	meetingCardDock   = 8
	meetingStripEdge  = 24 // the captions, from the screen's edge
	meetingStripTop   = 20
)

// meetingMenu is the menu open over the card.
type meetingMenu int

const (
	meetingMenuNone meetingMenu = iota
	meetingMenuMore
	meetingMenuTarget // the language each line is translated into
)

// meetingOverlayModel is the window's size: the face, and MenuH for the open
// menu beside it. A menu wider than a pill makes the window wider: the face
// is then at its right.
type meetingOverlayModel struct {
	Width, Height int
	FaceW, FaceH  int
	Radius        int
	MemoLines     bool // a voice memo shows what was just said
	NoticeH       int
	MenuW, MenuH  int
	// ContentW and ContentH are the face's once it is there; Moving: it is on
	// its way, FaceW by FaceH the room it has.
	ContentW, ContentH int
	Moving             bool
}

// window is the model with its window around the face and the menu.
func (m meetingOverlayModel) window() meetingOverlayModel {
	m.Width = max(m.FaceW, m.MenuW+meetingCardPadX) + 2*layout.Pad
	m.Height = m.FaceH + m.MenuH + 2*layout.Pad
	return m
}

// textLines is how many lines s takes at width.
func textLines(s, font string, size float32, weight int, width float32) float32 {
	face := ui.Font{Family: font, Size: size, Weight: weight}
	_, one := ui.ShapeText("x", face, 0).Size()
	_, all := ui.ShapeText(s, face, width).Size()
	return max(1, float32(math.Round(float64(all/one))))
}

// meetingOverlayLayoutModel is the card's size with menu open; over is the
// pointer on it, where a pill shows its controls. room is the screen's width, 0 for any.
func meetingOverlayLayoutModel(state meetingOverlayViewState, menu meetingMenu, over bool, room int) meetingOverlayModel {
	model := meetingOverlayModel{FaceW: meetingCardW, Radius: meetingCardRadius}
	switch state.Shape {
	case meetingShapeMemo, meetingShapePill:
		over = over || menu != meetingMenuNone
		model.FaceW, model.Radius = meetingPillWidth(state, over), meetingPillRadius
		if model.MemoLines = over && state.Shape == meetingShapeMemo; model.MemoLines {
			model.FaceW = max(model.FaceW, meetingMemoW)
		}
	case meetingShapeStrip:
		model.FaceW, model.Radius = meetingStripW, meetingStripRadius
		if room > 0 {
			model.FaceW = min(model.FaceW, room-2*meetingStripEdge)
		}
	}
	body := float32(0)
	switch {
	case state.Question != nil:
		body = meetingCardTitleH + 2 + meetingCardSubH + meetingCardAskGap + meetingCardBtnH + 12
	case state.Intro:
		body = meetingIntroH
	case state.Saved:
		body = meetingCardBtnH + 12
	case model.MemoLines:
		body = meetingMemoHeight(state, float32(model.FaceW-2*meetingMemoPadX))
	case model.Radius == meetingPillRadius:
	case state.Shape == meetingShapeStrip:
		// As high before the first words as with them.
		body = meetingCaptionLineH + meetingCaptionBottom - meetingCaptionUp
		if state.TargetTitle != "" && !state.OnlyTranslation {
			body += 4 + meetingCaptionSubH
		}
	case state.Note != "":
		body = meetingCardTitleH + meetingCardPadX
	default:
		width := float32(meetingCardW - 2*meetingCardPadX)
		if !state.NoSpeakers {
			width -= meetingCardBarW + meetingCardBarGap
		}
		body = meetingLinesHeight(state, width)
	}
	if problem := state.Problem; problem != nil && model.Radius != meetingPillRadius {
		room := float32(model.FaceW - 2*10 - 10 - 8 - 13 - 8)
		if problem.Action != "" {
			action, _ := ui.ShapeText(problem.Action, ui.Font{Size: 12}, 0).Size()
			room -= 8 + action + 2*4 + 1
		}
		model.NoticeH = 14 + max(20, int(meetingCardSubH*textLines(problem.Text, "", 12, 0, room)))
		body += float32(model.NoticeH + 8)
		if state.Shape == meetingShapeStrip {
			body += meetingCaptionUp // the captions are under the notice, not beside the row
		}
	}
	model.FaceH = min(meetingCardRowH+int(math.Ceil(float64(body))), meetingCardMaxH)
	model.MenuW, model.MenuH = meetingMenuSize(state, menu)
	model.ContentW, model.ContentH = model.FaceW, model.FaceH
	return model.window()
}

// meetingPillWidth is a pill's: the dot, the time and the mode's icon or a
// voice memo's waveform, and its controls when over.
func meetingPillWidth(state meetingOverlayViewState, over bool) int {
	elapsed, _ := ui.ShapeText(state.ElapsedText, ui.Font{Size: layout.CardRowSize, Weight: 600, Features: "tnum"}, 0).Size()
	width := meetingCardPadX + meetingStatDotW + meetingStatGap + int(math.Ceil(float64(elapsed))) + meetingStatPadX + meetingCardRowGap
	if state.Shape == meetingShapeMemo {
		width += meetingWaveW
	} else {
		width += 13
	}
	if state.Problem != nil {
		short, _ := ui.ShapeText(state.Problem.Short, ui.Font{Size: layout.CardNoteSize}, 0).Size()
		width += meetingCardRowGap + int(math.Ceil(float64(short))) + 2*5
	}
	if !over {
		return width + meetingCardPadX
	}
	buttons := 2 // End, More
	if state.CanFold {
		buttons++
	}
	return width + meetingCardRowGap + buttons*(meetingCardRowGap+meetingCardIconW) + 8
}

func meetingMemoHeight(state meetingOverlayViewState, width float32) float32 {
	if len(state.Rows) == 0 {
		return meetingCardLineH + 12
	}
	height := float32(12 + meetingMemoGap*(len(state.Rows)-1))
	for _, row := range state.Rows {
		height += meetingCardLineH * textLines(row.Text, state.Font, 13, 0, width)
	}
	return height
}

func meetingLinesHeight(state meetingOverlayViewState, width float32) float32 {
	height := float32(12)
	for index, row := range state.Rows {
		if index > 0 {
			height += meetingCardGap
		}
		if row.First && row.Who != "" {
			height += meetingCardSubH
		}
		height += meetingCardLineH * textLines(row.Text, state.Font, 13, 0, width)
		if row.Translation != "" {
			height += 1 + meetingCardSubH*textLines(row.Translation, "", 12, 0, width)
		}
	}
	return height
}

// meetingMenuSize is the open menu's box, with its gap to the card.
func meetingMenuSize(state meetingOverlayViewState, menu meetingMenu) (width, height int) {
	labels, hints := []string{}, []string{}
	switch menu {
	case meetingMenuTarget:
		width, height = 190, len(state.Targets)*meetingMenuRowH
		for _, option := range state.Targets {
			labels = append(labels, option.Title)
			if option.ID == "" {
				height += meetingMenuRuleH
			}
		}
	case meetingMenuMore:
		width = 210
		for _, option := range state.MoreItems {
			labels = append(labels, option.Label)
			if option.Hint != "" {
				hints = append(hints, option.Hint)
				height += meetingMenuHintRowH
			} else {
				height += meetingMenuRowH
			}
			if option.Rule {
				height += meetingMenuRuleH
			}
		}
	default:
		return 0, 0
	}
	fit := func(texts []string, size float32, icon int) {
		for _, text := range texts {
			w, _ := ui.ShapeText(text, ui.Font{Size: size}, 0).Size()
			width = max(width, int(math.Ceil(float64(w)))+2*meetingMenuPad+4+14+6+icon+8+1)
		}
	}
	fit(labels, 13, 0)
	fit(hints, layout.MeetingMenuHint, meetingMenuIconW)
	return min(width, meetingMenuMaxW), min(height+2*meetingMenuPad, meetingMenuMaxH) + meetingMenuGap
}

// meetingMenuOrigin is where along a menu's width its button is, 0 to 1: the
// menu grows from there. The buttons end at the menu's right edge.
func meetingMenuOrigin(state meetingOverlayViewState, menu meetingMenu, width int) float32 {
	button := meetingCardIconW + meetingCardRowGap
	from := meetingCardIconW / 2 // ⋯
	if state.CanFold {
		from += button
	}
	if menu == meetingMenuTarget {
		from += 2 * button // past End
	}
	return max(0, 1-float32(from)/float32(max(width, 1)))
}

// meetingCardHome is where the card first shows: at the bottom right, over
// the Dock, off the main window's own buttons at the top. area is the
// screen's work area, screen all of it.
func meetingCardHome(area, screen mygo.Rectangle) mygo.Point {
	return mygo.Point{
		X: area.X + area.Width - meetingCardRight,
		Y: min(screen.Y+screen.Height-meetingCardBottom, area.Y+area.Height-meetingCardDock),
	}
}

// meetingStripHome is the bottom right corner of a card w wide and h high
// at the middle of the screen's bottom edge, or its top one: the captions'.
func meetingStripHome(area, screen mygo.Rectangle, w, h int, top bool) mygo.Point {
	x := screen.X + (screen.Width+w)/2
	if top {
		return mygo.Point{X: x, Y: area.Y + meetingStripTop + h}
	}
	return mygo.Point{X: x, Y: min(screen.Y+screen.Height-meetingStripEdge, area.Y+area.Height-meetingCardDock)}
}

// meetingCardFrame is the window that has the card's bottom right corner at
// corner, moved to stay on area, and whether the menu is under the card:
// the menu opens over it wherever there is room.
func meetingCardFrame(model meetingOverlayModel, corner mygo.Point, area mygo.Rectangle) (frame mygo.Rectangle, menuBelow bool) {
	width := model.Width - 2*layout.Pad
	x := max(min(corner.X-width, area.X+area.Width-width), area.X)
	y := max(min(corner.Y-model.FaceH, area.Y+area.Height-model.FaceH), area.Y)
	menuBelow = model.MenuH > 0 && y-model.MenuH < area.Y && y+model.FaceH+model.MenuH <= area.Y+area.Height
	frame = mygo.Rectangle{X: x - layout.Pad, Y: y - layout.Pad, Width: model.Width, Height: model.Height}
	if !menuBelow {
		frame.Y -= model.MenuH
	}
	return frame, menuBelow
}

// meetingCardCorner is the card's bottom right corner in a window at frame.
func meetingCardCorner(frame mygo.Rectangle, model meetingOverlayModel, menuBelow bool) mygo.Point {
	bottom := frame.Y + frame.Height - layout.Pad
	if menuBelow {
		bottom -= model.MenuH
	}
	return mygo.Point{X: frame.X + frame.Width - layout.Pad, Y: bottom}
}
