package main

// The meeting card's drawing: a row of controls, and under it a question, a
// line that waits, the captions, or the last lines said. Its window is
// meeting_overlay_window.go's, its sizes meeting_overlay_view.go's.

import (
	"math"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type meetingOverlayLocalUI struct {
	menu meetingMenu
	// open is the menu as it was drawn last, leaving the one that fades out.
	open, leaving meetingMenuShown
	face          meetingFaceMotion
	// menuBelow: the menu is under the card, which has no room over it.
	menuBelow bool
	question  string // the user's or the quiet's (meetingAskQuiet, …)
	list      ui.ScrollState
	// over: the pointer is on the card. controls: where the captions'
	// controls were drawn, the only part of them that takes clicks.
	over     bool
	controls []ui.Rect
	copied   time.Time // when ⋯ last copied the transcript: it shows a tick
	// keyed: a control has the keyboard's focus, which keeps a pill open.
	keyed bool
	// pointer says whether the pointer is on a pill, by its place on the
	// screen: the window's own is stale once the pill grew or shrank under a
	// still pointer, and it flickered between the two. nil: the window's.
	pointer func() bool
}

type meetingOverlayAnimation struct {
	motion bool
	phase  float64
}

type meetingOverlayFaceStyle struct {
	alpha   float32
	palette string
	font    string
	dark    bool // note (luojiaxuan): settings.Overlay.Dark
}

func meetingOverlayContent(
	state func() meetingOverlayViewState,
	model func() meetingOverlayModel,
	actions meetingOverlayActions,
	local *meetingOverlayLocalUI,
	animation func() meetingOverlayAnimation,
	style func() meetingOverlayFaceStyle,
) mygo.Content {
	return hudContent(func(c *ui.Context) {
		meetingOverlayView(c, state(), model(), actions, local, animation(), style())
	})
}

func meetingOverlayView(
	c *ui.Context,
	state meetingOverlayViewState,
	model meetingOverlayModel,
	actions meetingOverlayActions,
	local *meetingOverlayLocalUI,
	animation meetingOverlayAnimation,
	style meetingOverlayFaceStyle,
) {
	strip, row := state.Shape == meetingShapeStrip, model.Radius == meetingPillRadius
	c.SetTheme(overlayTheme(style.palette, style.dark || strip))
	defer c.Root().Background(ui.Transparent)
	if !animation.motion {
		c.DisableAnimations()
	}
	ui.Column(c).Fill().Padding(layout.Pad).Children(func() {
		if model.MenuH > 0 && !local.menuBelow {
			ui.Box(c).Height(float32(model.MenuH)).Shrink(0)
		}
		face := faceStyle(c, ui.Column(c.Key("mt-face")), float32(model.Radius), style.alpha).Width(float32(model.FaceW)).Height(float32(model.FaceH)).Shrink(0).AlignSelf(ui.End).Label(i18n.T("Meeting card"))
		if model.Moving {
			size := local.face.size(c.Now())
			face.Width(size[0]).Height(size[1]).Margin(float32(model.FaceH)-size[1], 0, 0).Clip()
			c.After(frameTime)
		}
		hovered := face.Hovered()
		if row && local.pointer != nil {
			if hovered = local.pointer(); hovered != face.Hovered() {
				c.After(100 * time.Millisecond) // the window's own catches up
			}
		}
		over := hovered || face.FocusWithin() || local.menu != meetingMenuNone
		if strip {
			over = over || local.over
			solid := face.Animate("solid", b2f(over), motionQuick) // easier to read under the pointer
			face.Background(ui.RGB(14, 18, 17).Alpha(.82+.14*solid)).Shadow(0, 0, 0, hairline, ui.RGB(255, 255, 255).Alpha(.14))
		} else {
			face.DragWindow()
		}
		if held := hovered || local.keyed && face.FocusWithin(); row && held != local.over {
			actions.meetingCardPointer(held)
		}
		local.keyed = false
		var inside ui.Element
		face.Children(func() {
			inside = ui.Column(c.Key("mt-inside")).Width(float32(model.ContentW - 2*layout.Border)).Height(float32(model.ContentH - 2*layout.Border)).Shrink(0)
		})
		inside.Children(func() {
			meetingCardRow(c, state, actions, local, animation, over)
			if state.Problem != nil && !row {
				meetingCardNotice(c, state.Problem, model.NoticeH, actions)
			}
			switch {
			case strip:
				meetingCardCaption(c, state, animation, style.font)
			case model.MemoLines:
				meetingCardMemo(c, state, animation, style.font)
			case !row:
				meetingCardBody(c, state, actions, animation, style)
			}
			if local.menu != meetingMenuNone && (!row || model.MemoLines) { // a click beside the menu closes it
				if ui.ButtonBase(c.Key("mt-menu-close")).Absolute().Left(0).Right(0).Top(meetingCardRowH).Bottom(0).Label(i18n.T("Close the menu")).Clicked() {
					actions.toggleMeetingMenu(local.menu)
				}
			}
		})
		if model.MenuH > 0 {
			shown := meetingMenuShown{menu: local.menu, state: state}
			if local.menu == meetingMenuNone {
				shown = local.leaving
			}
			meetingCardMenu(c, shown, model, actions, local)
		}
	})
}

func b2f(on bool) float32 {
	if on {
		return 1
	}
	return 0
}

// meetingModeIcon is a mode's, the same on the card, its menu, a pill and
// the list of meetings.
func meetingModeIcon(mode string) icons.Icon {
	switch mode {
	case "captions", "subtitles":
		return icons.LineCaptions
	case "recording":
		return icons.LineWaveform
	}
	return icons.LinePeople
}

// meetingCardWave is a voice memo's waveform: the microphone's last levels,
// flat while it is paused.
func meetingCardWave(c *ui.Context, state meetingOverlayViewState, animation meetingOverlayAnimation) {
	ink := tok(c.Theme()).AccentInk
	if state.Paused {
		ink = tok(c.Theme()).Ink(.35)
	}
	if animation.motion && !state.Paused {
		c.After(layout.Tick)
	}
	levels := state.Levels
	if n := len(levels); n > meetingWaveBars {
		levels = levels[n-meetingWaveBars:]
	}
	ui.Box(c.Key("mt-wave")).Size(meetingWaveW, 16).Shrink(0).Label(i18n.T("Input level")).Draw(func(p *ui.Painter, r ui.Rect) {
		for i := range meetingWaveBars {
			h := float32(3)
			if at := i - (meetingWaveBars - len(levels)); at >= 0 {
				h += 13 * float32(min(max(levels[at], 0), 1))
			}
			if animation.motion && !state.Paused {
				h = min(16, h+float32(1+math.Sin(animation.phase*6+float64(i)*1.7)))
			}
			p.Fill(ui.Rect{X: r.X + float32(i)*4, Y: r.Y + (r.H-h)/2, W: 2, H: h}, ink, 1)
		}
	})
}

func meetingCardIconButton(c *ui.Context, icon icons.Icon, label string, ink ui.Color) ui.Element {
	return meetingCardIconFace(c, label).Children(func() { ui.Icon(c, icon.Linear).Size(16, 16).TextColor(ink).Shrink(0) })
}

func meetingCardIconFace(c *ui.Context, label string) ui.Element {
	k := tok(c.Theme())
	return buttonFace(ui.ButtonBase(c).Size(meetingCardIconW, 24).Radius(6).Center().Shrink(0).Label(label).Tooltip(label), ui.Color{}, k.Ink(.08), k.Ink(.12))
}

// meetingCardTextButton is a word, or an icon and a word.
func meetingCardTextButton(c *ui.Context, icon *icons.Icon, text, label string, ink ui.Color) ui.Element {
	k := tok(c.Theme())
	button := ui.ButtonBase(c).Height(24).MinWidth(24).Padding(0, 5).Gap(4).Radius(6).Center().Shrink(0).Label(label)
	return buttonFace(button, ui.Color{}, k.Ink(.08), k.Ink(.12)).Children(func() {
		if icon != nil {
			ui.Icon(c, icon.Linear).Size(13, 13).TextColor(ink).Shrink(0)
		}
		if text != "" {
			cardNote(c, text).TextColor(ink).SingleLine().Ellipsis("…").MinWidth(0)
		}
	})
}

// meetingCardNotice says what is wrong with the recording, over the transcript.
func meetingCardNotice(c *ui.Context, problem *meetingProblemViewState, height int, actions meetingOverlayActions) {
	k := tok(c.Theme())
	ui.Row(c.Key("mt-problem")).Height(float32(height)).Shrink(0).Margin(0, 10-layout.Border, 8).Padding(0, 8, 0, 10).Gap(8).Radius(8).Background(k.Ink(.05)).AlignItems(ui.Center).Children(func() {
		ui.Icon(c, icons.LineAlert.Linear).Size(13, 13).TextColor(k.Warning).Shrink(0)
		cardNote(c, problem.Text).FixedLineHeight(meetingCardSubH).TextColor(k.Text).Grow(1).MinWidth(0)
		if problem.Action != "" {
			allow := ui.ButtonBase(c.Key("mt-problem-act")).Height(20).Padding(0, 4).Radius(6).Center().Shrink(0).Label(problem.Action)
			if allow.Hovered() {
				allow.Background(k.Ink(.06))
			}
			if allow.Children(func() { cardNote(c, problem.Action).TextColor(k.AccentInk).SingleLine() }).Clicked() {
				actions.allowMeetingSystemAudio()
			}
		}
	})
}

func meetingCardBody(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions, animation meetingOverlayAnimation, style meetingOverlayFaceStyle) {
	switch {
	case state.Question != nil:
		meetingCardAsks(c, state.Question, actions)
	case state.Intro:
		meetingCardIntro(c, state, actions)
	case state.Saved:
		ui.Row(c.Key("mt-saved")).Height(meetingCardBtnH).Shrink(0).Margin(0, 10-layout.Border, 12, meetingCardPadX-layout.Border).Gap(8).AlignItems(ui.Center).Children(func() {
			cardRow(c, i18n.T("Saved to Meetings")).SingleLine().Grow(1).MinWidth(0)
			if state.CanKeepRecording && meetingCardButton(c.Key("mt-keep"), &icons.LineMicrophone, i18n.T("Continue recording"), meetingButtonPlain).Clicked() {
				actions.keepMeetingRecording()
			}
			if meetingCardButton(c.Key("mt-open"), nil, i18n.T("Open"), meetingButtonPrimary).Clicked() {
				actions.openSavedMeeting()
			}
		})
	case state.Note != "":
		shimmerText(c, state.Note, animation).FontSize(layout.CardRowSize).SingleLine().Ellipsis("…").Margin(0, meetingCardPadX-layout.Border, meetingCardPadX)
	default:
		meetingCardTranscript(c, state.Rows, !state.NoSpeakers, style.font)
	}
}

// meetingCardTranscript is the last lines said, each beside a bar in its
// speaker's colour, the oldest fainter: a name where the speaker changes. A card at its tallest keeps the newest in sight.
// With no speakers to tell apart it is the text alone.
func meetingCardTranscript(c *ui.Context, rows []meetingOverlayTranscriptRow, speakers bool, font string) {
	meetingCardNewest(c.Key("mt-lines")).Gap(meetingCardGap).Padding(0, meetingCardPadX-layout.Border, 12-layout.Border).Children(func() {
		for index, row := range rows {
			line := ui.Row(c.Key(row.Key)).Gap(meetingCardBarGap).AlignItems(ui.Stretch).Shrink(0)
			if index == 0 && len(rows) > 1 {
				line.Opacity(.5)
			}
			line.Children(func() {
				ink, who := speakerColor(row.SpeakerID, c.Theme().Dark), row.Who
				if who == "" {
					who = i18n.T("Another speaker")
				}
				if speakers {
					ui.Box(c).Width(meetingCardBarW).Radius(2).Background(ink).Shrink(0).Role(ui.RoleImage).Label(who)
				}
				ui.Column(c).Grow(1).MinWidth(0).Children(func() {
					if row.First && row.Who != "" {
						cardNote(c, row.Who).FontWeight(600).FixedLineHeight(meetingCardSubH).TextColor(ink).SingleLine().Ellipsis("…")
					}
					readingFont(cardRow(c, row.Text).FixedLineHeight(meetingCardLineH), font)
					if row.Translation != "" {
						cardNote(c, row.Translation).FixedLineHeight(meetingCardSubH).Margin(1, 0, 0)
					}
				})
			})
		}
	})
}

// meetingCardNewest is the room under the row, its text at the bottom: what
// does not fit is cut at the top.
func meetingCardNewest(c *ui.Context) (text ui.Element) {
	ui.Box(c).Grow(1).MinHeight(0).Clip().Children(func() {
		text = ui.Column(c).Absolute().Left(0).Right(0).Bottom(0)
	})
	return text
}

// meetingCardMemo is a voice memo's last two sentences, under the pointer.
func meetingCardMemo(c *ui.Context, state meetingOverlayViewState, animation meetingOverlayAnimation, font string) {
	lines := meetingCardNewest(c.Key("mt-memo")).Gap(meetingMemoGap).Padding(0, meetingMemoPadX-layout.Border, 12-layout.Border).
		Transition(ui.ElementTransition{Duration: motionQuick, Ease: easeOut, Enter: &ui.Motion{}})
	lines.Children(func() {
		if len(state.Rows) == 0 {
			shimmerText(c, state.Note, animation).FontSize(layout.CardRowSize).FixedLineHeight(meetingCardLineH).SingleLine()
			return
		}
		for index, row := range state.Rows {
			line := readingFont(cardRow(c.Key(row.Key), row.Text).FixedLineHeight(meetingCardLineH), font)
			if index < len(state.Rows)-1 {
				line.Opacity(.5)
			}
		}
	})
}

// meetingCardCaption is captions as on a screen: the newest sentence and
// its translation, a line each.
func meetingCardCaption(c *ui.Context, state meetingOverlayViewState, animation meetingOverlayAnimation, font string) {
	white, up := ui.RGB(255, 255, 255), float32(meetingCaptionUp)
	if state.Problem != nil {
		up = 0
	}
	lines := ui.Column(c.Key("mt-captions")).Gap(4).Margin(-up, 0, 0).Padding(0, meetingCaptionPadX, meetingCaptionBottom).PassThrough()
	lines.Children(func() {
		if len(state.Rows) == 0 {
			ui.Row(c).Height(meetingCaptionLineH).Center().Children(func() {
				shimmerText(c, state.Note, animation).FontSize(layout.CardRowSize).SingleLine()
			})
			return
		}
		row := state.Rows[len(state.Rows)-1]
		line := func(text ui.Element) ui.Element {
			return readingFont(text.TextAlign(ui.Center).SingleLine().Ellipsis("…").FillWidth().Shrink(0), font)
		}
		line(ui.Text(c, row.Text).FontSize(layout.MeetingCaption).FixedLineHeight(meetingCaptionLineH).TextColor(white)).FontWeight(readingWeight(font, 500))
		if row.Translation != "" && row.Translation != row.Text {
			line(ui.Text(c, row.Translation).FontSize(layout.MeetingCaptionSub).FixedLineHeight(meetingCaptionSubH).TextColor(white.Alpha(.72)))
		}
	})
}

// shimmerText is text that waits: a light runs over it from the left.
func shimmerText(c *ui.Context, text string, animation meetingOverlayAnimation) ui.Element {
	k := tok(c.Theme())
	rest := k.Ink(.55)
	if !animation.motion {
		return ui.Text(c, text).TextColor(rest)
	}
	c.After(layout.Tick)
	const cycle, reach = 2.4, 0.3
	at := float32(animation.phase/cycle - float64(int(animation.phase/cycle)))
	at = at*at*(3-2*at)*2 - .5 // from before the text to past it
	runes := []rune(text)
	spans := make([]ui.Span, len(runes))
	for i, r := range runes {
		away := (float32(i)+.5)/float32(len(runes)) - at
		light := max(0, 1-max(away, -away)/reach)
		spans[i] = ui.Span{Text: string(r), Color: rest.Mix(k.Live, light)}
	}
	return ui.RichText(c, spans...).Label(text)
}

// meetingCardMenu is the open menu, over the card (or under it, with no room over).
func meetingCardMenu(c *ui.Context, shown meetingMenuShown, model meetingOverlayModel, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	state, going := shown.state, local.menu == meetingMenuNone
	k := tok(c.Theme())
	box := ui.Column(c.Key("mt-menu")).Absolute().Width(float32(model.MenuW)).Height(float32(model.MenuH-meetingMenuGap)).
		Radius(9).Background(k.Pop).Shadow(0, 0, 0, hairline, k.PopLine).Shadow(0, 12, 36, 0, k.Shade(.5))
	if local.menuBelow {
		box.Bottom(layout.Pad)
	} else {
		box.Top(layout.Pad)
	}
	box.Right(layout.Pad + 8)
	menuGrows(box, meetingMenuOrigin(state, shown.menu, model.MenuW), b2f(!local.menuBelow))
	if gone := box.AnimateTo("gone", b2f(going), ui.Animation{Duration: motionLeave, Ease: easeIn}); going {
		box.PassThrough().Opacity(1-gone).Scale(1-.04*gone, 1-.04*gone)
	}
	row := func(key any, icon *icons.Icon, name, hint string, chosen, danger bool) bool {
		return meetingMenuRow(c.Key(key), icon, name, hint, chosen, danger).Clicked()
	}
	box.Children(func() {
		ui.Scroll(c.Key("mt-menu-scroll")).Fill().TrackScroll(&local.list).Children(func() {
			ui.Column(c).Padding(meetingMenuPad).Children(func() {
				switch shown.menu {
				case meetingMenuTarget:
					for _, option := range state.Targets {
						if row("mt-target-"+option.ID, nil, option.Title, "", option.Selected, false) {
							actions.meetingSetTargetID(option.ID)
						}
						if option.ID == "" {
							meetingMenuRule(c)
						}
					}
				case meetingMenuMore:
					for _, option := range state.MoreItems {
						if option.Rule {
							meetingMenuRule(c)
						}
						var icon *icons.Icon
						if option.Mode != "" {
							of := meetingModeIcon(option.Mode)
							icon = &of
						}
						if row("mt-"+option.ID, icon, option.Label, option.Hint, option.Checked, option.Danger) {
							actions.chooseMeetingMore(option.ID)
						}
					}
				}
			})
		})
	})
}

func meetingMenuRule(c *ui.Context) {
	ui.Box(c).Height(1).Shrink(0).Margin(meetingMenuPad, 6).Background(tok(c.Theme()).Ink(.1))
}

// meetingMenuRow is an item of a meeting card's menu, as macOS's.
func meetingMenuRow(c *ui.Context, icon *icons.Icon, name, hint string, chosen, danger bool) ui.Element {
	k := tok(c.Theme())
	height := float32(meetingMenuRowH)
	if hint != "" {
		height = meetingMenuHintRowH
	}
	button := ui.ButtonBase(c).Height(height).FillWidth().Padding(0, 8, 0, 4).Gap(6).Radius(5).AlignItems(ui.Center).Justify(ui.Start).Shrink(0).Label(name).Checked(chosen)
	ink := k.Text
	if danger {
		ink = k.Danger
	}
	if button.Hovered() {
		fill := k.Accent
		ink = k.OnAccent
		if danger {
			fill, ink = k.Danger, ui.Hex("#ffffff")
		}
		button.Background(fill)
	}
	return button.Children(func() {
		ui.Box(c).Width(14).Shrink(0).Center().Children(func() {
			if chosen {
				ui.Icon(c, icons.LineCheck.Linear).Size(11, 11).TextColor(ink).Shrink(0)
			}
		})
		if icon != nil {
			ui.Icon(c, icon.Linear).Size(16, 16).TextColor(ink.Alpha(.75)).Shrink(0).Margin(0, 2, 0, 0)
		}
		ui.Column(c).Grow(1).MinWidth(0).Gap(1).Children(func() {
			cardRow(c, name).TextColor(ink).SingleLine().Ellipsis("…")
			if hint != "" {
				ui.Text(c, hint).FontSize(layout.MeetingMenuHint).TextColor(ink.Alpha(.6)).SingleLine().Ellipsis("…")
			}
		})
	})
}
